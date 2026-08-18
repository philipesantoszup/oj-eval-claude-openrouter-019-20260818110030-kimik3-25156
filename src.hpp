#pragma once
#include "simulator.hpp"
namespace sjtu {

/*
 * Mini-Aidiv-N: GPU Memory Optimization for Attention
 * -----------------------------------------------------
 * Round r (1-based) computes  O = softmax(Q K^T) V  with
 *   Q : r x d, K : r x d (first r keys), V : r x d (first r values).
 *
 * Cost-model analysis
 * -------------------
 * The simulator charges MatMul(A[m x n], B[n x q]) as
 *     5 * size(A) * size(B) = 5 * m * n^2 * q  cycles,
 * i.e. the *inner* dimension n is paid for quadratically.  A direct
 * Q K^T therefore costs 5 * d^2 * r^2 (about 1.3e6 * r^2 with d = 512),
 * adding up to ~1.5e10 cycles over all 32 rounds.
 *
 * Because the charge factorises over the inner dimension, splitting the
 * inner product into rank-1 outer products is vastly cheaper:
 *     Q K^T = sum_c Q[:,c] (r x 1) @ K[:,c]^T (1 x r)
 * costing 5*r*r per term plus one r x r MatAdd, i.e. ~6*r*r per column
 * and ~3072*r*r per round overall - a ~400x reduction.  The same trick
 * handles P V = sum_c P[:,c] (r x 1) @ V[c,:] (1 x d).
 *
 * Softmax needs no max-subtraction here (scores lie in ~[1.1, 1.5], so
 * exp() stays tiny).  Rows are normalised on the small r x r score matrix
 * (GetRow + Sum + MatDiv per row), far cheaper than dividing the r x d
 * output.  The normalised rows are then concatenated back into P so that
 * GetColumn(P, c) yields P[:,c] for the output outer products.
 *
 * Data placement
 * --------------
 * All keys/values are moved to SRAM once (IO instructions overlap the
 * calculation queue).  K is kept transposed as a growing (d x r) matrix,
 * so the c-th "column of K" is just GetRow(Kt, c).  Each query lives in
 * SRAM only for its own round and is released right after scoring.  The
 * finished answer is moved back to HBM and committed.
 */

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());
  const size_t n = keys.size();

  // Bring every key and value row to SRAM once and for all.  These IO
  // instructions run in parallel with the calculation queue.
  for (size_t j = 0; j < n; ++j) {
    gpu_sim.MoveMatrixToSharedMem(keys[j]);
    gpu_sim.MoveMatrixToSharedMem(values[j]);
  }

  Matrix *Kt = nullptr;  // d x r matrix of the keys seen so far, transposed.

  for (size_t i = 0; i < n; ++i) {
    Matrix *current_query = rater.GetNextQuery();  // r x d, in HBM
    const size_t r = current_query->GetRowNum();
    const size_t d = current_query->GetColumnNum();

    // ---- IO: fetch this round's query (overlaps with the calcs below) --
    gpu_sim.MoveMatrixToSharedMem(current_query);

    // ---- Grow Kt: append k_r as a new (d x 1) column ------------------
    Matrix *kcol = matrix_memory_allocator.Allocate("kcol");
    gpu_sim.Copy(keys[i], kcol, kInSharedMemory);   // private 1 x d copy
    gpu_sim.ReleaseMatrix(keys[i]);  // original key row is no longer needed
    gpu_sim.Transpose(kcol, kInSharedMemory);       // -> d x 1
    if (Kt == nullptr) {
      Kt = kcol;
    } else {
      Matrix *kt_new = matrix_memory_allocator.Allocate("Kt");
      gpu_sim.Concat(Kt, kcol, kt_new, /*axis=*/1, kInSharedMemory);
      gpu_sim.ReleaseMatrix(Kt);
      gpu_sim.ReleaseMatrix(kcol);
      Kt = kt_new;
    }

    // ---- S = Q K^T as a sum of rank-1 outer products -------------------
    // S = sum_{c=0}^{d-1} Q[:,c] (r x 1) @ Kt[c,:] (1 x r)
    Matrix *S = nullptr;
    for (size_t c = 0; c < d; ++c) {
      Matrix *qc = matrix_memory_allocator.Allocate("qc");  // r x 1
      gpu_sim.GetColumn(current_query, c, qc, kInSharedMemory);
      Matrix *kc = matrix_memory_allocator.Allocate("kc");  // 1 x r
      gpu_sim.GetRow(Kt, c, kc, kInSharedMemory);
      Matrix *oc = matrix_memory_allocator.Allocate("oc");  // r x r
      gpu_sim.MatMul(qc, kc, oc);
      gpu_sim.ReleaseMatrix(qc);
      gpu_sim.ReleaseMatrix(kc);
      if (S == nullptr) {
        S = oc;
      } else {
        Matrix *s_new = matrix_memory_allocator.Allocate("S");
        gpu_sim.MatAdd(S, oc, s_new);
        gpu_sim.ReleaseMatrix(S);
        gpu_sim.ReleaseMatrix(oc);
        S = s_new;
      }
    }
    gpu_sim.ReleaseMatrix(current_query);  // query is dead after scoring

    // ---- E = exp(S) ----------------------------------------------------
    Matrix *E = matrix_memory_allocator.Allocate("E");
    gpu_sim.MatExp(S, E);
    gpu_sim.ReleaseMatrix(S);

    // ---- Row-wise softmax normalisation on the small r x r matrix ------
    // p[j] = E[j,:] / sum(E[j,:]) is row j of P.
    std::vector<Matrix *> p(r, nullptr);
    for (size_t j = 0; j < r; ++j) {
      Matrix *ej = matrix_memory_allocator.Allocate("ej");  // 1 x r
      gpu_sim.GetRow(E, j, ej, kInSharedMemory);
      Matrix *dj = matrix_memory_allocator.Allocate("dj");  // 1 x 1
      gpu_sim.Sum(ej, dj);
      Matrix *pj = matrix_memory_allocator.Allocate("pj");  // 1 x r
      gpu_sim.MatDiv(ej, dj, pj);
      gpu_sim.ReleaseMatrix(ej);
      gpu_sim.ReleaseMatrix(dj);
      p[j] = pj;
    }
    gpu_sim.ReleaseMatrix(E);

    // ---- O = P V, computed one output row at a time --------------------
    // O[j,:] = sum_{c=0}^{r-1} P[j,c] * V[c,:].  Each term is a (1 x 1) x
    // (1 x d) MatMul of the scalar P[j,c] with a value row, so the
    // temporary footprint stays O(d) instead of O(r*d) for a full outer
    // product accumulation.
    Matrix *O = nullptr;
    for (size_t j = 0; j < r; ++j) {
      Matrix *o_row = nullptr;  // 1 x d
      for (size_t c = 0; c < r; ++c) {
        Matrix *s = matrix_memory_allocator.Allocate("s");  // 1 x 1
        gpu_sim.GetColumn(p[j], c, s, kInSharedMemory);
        Matrix *scaled = matrix_memory_allocator.Allocate("scaled");
        // (1 x 1) @ (1 x d): scalar P[j,c] times value row V[c,:].
        gpu_sim.MatMul(s, values[c], scaled);
        gpu_sim.ReleaseMatrix(s);
        if (o_row == nullptr) {
          o_row = scaled;
        } else {
          Matrix *o_new = matrix_memory_allocator.Allocate("o");
          gpu_sim.MatAdd(o_row, scaled, o_new);
          gpu_sim.ReleaseMatrix(o_row);
          gpu_sim.ReleaseMatrix(scaled);
          o_row = o_new;
        }
      }
      gpu_sim.ReleaseMatrix(p[j]);
      if (O == nullptr) {
        O = o_row;
      } else {
        Matrix *o_new = matrix_memory_allocator.Allocate("O");
        gpu_sim.Concat(O, o_row, o_new, /*axis=*/0, kInSharedMemory);
        gpu_sim.ReleaseMatrix(O);
        gpu_sim.ReleaseMatrix(o_row);
        O = o_new;
      }
    }

    // ---- Ship the answer to HBM and commit -----------------------------
    gpu_sim.MoveMatrixToGpuHbm(O);

    gpu_sim.Run(false, &matrix_memory_allocator);
    rater.CommitAnswer(*O);
  }
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu
