# Distributed Matrix Multiplication with MPI (C)

`matrix_mpi.c` multiplies two N×N integer matrices, C = A × B, across several processes using MPI. It also runs the same multiplication on one process and checks that both results match.

## What the program does

1. **Process 0 (root)** creates matrices A and B filled with random digits 0–9. A fixed seed (42) is used, so every run gives the same numbers.
2. **B is broadcast** to all processes (`MPI_Bcast`).
3. **The rows of A are split** across the processes (`MPI_Scatterv`). If N doesn't divide evenly, the first few processes get one extra row.
4. **Each process multiplies** its rows of A by B.
5. **The results are gathered** back on process 0 (`MPI_Gatherv`).
6. **Process 0 verifies** the result by multiplying serially and comparing every element. It then prints the timings and `PASSED` or `FAILED`.

Each process prints which rows it computed.

## Requirements

- An MPI implementation:
  - **Windows:** Microsoft MPI (runtime + SDK) and a C compiler (Visual Studio Build Tools, `cl`)
  - **Linux/macOS:** Open MPI (`openmpi-bin` and `libopenmpi-dev` on Debian/Ubuntu, `brew install open-mpi` on macOS)

## Build

**Linux / macOS:**
```
mpicc -O2 -o matrix_mpi matrix_mpi.c
```

**Windows** (Developer Command Prompt for Visual Studio, with MS-MPI SDK in its default folder):
```
cl /I"C:\Program Files (x86)\Microsoft SDKs\MPI\Include" matrix_mpi.c /link /LIBPATH:"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x86" msmpi.lib
```
Use `Lib\x64` instead of `Lib\x86` if your compiler is 64-bit.

## Run

```
mpirun -np 4 ./matrix_mpi [N]          # Linux / macOS (Open MPI may need --oversubscribe or --allow-run-as-root)
mpiexec -n 4 matrix_mpi.exe [N]        # Windows
```

- `-np 4` / `-n 4`: number of processes.
- `N`: matrix size (optional, default **8**).

Examples:
```
mpiexec -n 4 matrix_mpi.exe 6
mpiexec -n 3 matrix_mpi.exe 300
```

## Output

For small matrices (N ≤ 10), the program prints A, B, and the result C. For larger matrices it prints only the summary.

```
Distributed matrix multiplication with MPI
Matrix size: 6 x 6 * 6 x 6, processes: 4
...
Rank 0 computed rows 0 to 1
Rank 1 computed rows 2 to 3
Rank 2 computed rows 4 to 4
Rank 3 computed rows 5 to 5
...
Performance Results
-------------------
Parallel time (MPI) : 0.000149 seconds
Serial time (check) : 0.000001 seconds
Verification        : PASSED (matches serial result)
```

- **Parallel time** covers broadcast, scatter, compute, and gather.
- **Serial time** is the single-process check, not part of the parallel run.
- The rank lines can appear out of order, because each process prints separately.

## Notes and limits

- Uses `int` for all values, so very large results can overflow. Keep N modest, or the values small.
- Process 0 holds the full matrices in memory. Non-root processes hold only their rows of A plus all of B.
- Timings for small N are dominated by overhead and are not meaningful as a speedup measure. Use N = 300 or more to compare process counts.
- Works with any number of processes, including more processes than rows (extra processes get zero rows).
