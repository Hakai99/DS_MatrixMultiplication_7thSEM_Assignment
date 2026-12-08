// Distributed System CASUAL ORDERING Matrix Multiplication using MPI (C)

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define MAX_PRINT 10  

static void fill_random(int *m, int n) {
    for (int i = 0; i < n * n; i++)
        m[i] = rand() % 10;
}

static void print_matrix(const char *title, const int *m, int rows, int cols) {
    printf("%s (%d x %d):\n", title, rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++)
            printf("%5d", m[i * cols + j]);
        printf("\n");
    }
    printf("\n");
}

static void multiply_rows(const int *A_part, const int *B, int *C_part, int rows, int n) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < n; j++) {
            int sum = 0;
            for (int k = 0; k < n; k++)
                sum += A_part[i * n + k] * B[k * n + j];
            C_part[i * n + j] = sum;
        }
}

int main(int argc, char *argv[]) {
    int rank, size;
    int n = 8;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc > 1) n = atoi(argv[1]);
    if (n <= 0) {
        if (rank == 0) fprintf(stderr, "Usage: %s [N]  (N must be > 0)\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    int *sendcounts = malloc(size * sizeof(int));  
    int *displs     = malloc(size * sizeof(int));
    int *recvcounts = malloc(size * sizeof(int));  
    int *rdispls    = malloc(size * sizeof(int));
    int offset = 0;
    for (int r = 0; r < size; r++) {
        int rows = n / size + (r < n % size ? 1 : 0);
        sendcounts[r] = rows * n;
        recvcounts[r] = rows * n;
        displs[r]  = offset;
        rdispls[r] = offset;
        offset += rows * n;
    }
    int my_rows = sendcounts[rank] / n;

    int *A = NULL, *C = NULL;
    int *B = malloc(n * n * sizeof(int));
    int *A_part = malloc((my_rows * n + 1) * sizeof(int)); 
    int *C_part = malloc((my_rows * n + 1) * sizeof(int));

    if (rank == 0) {
        srand(42); 
        A = malloc(n * n * sizeof(int));
        C = malloc(n * n * sizeof(int));
        fill_random(A, n);
        fill_random(B, n);
        printf("Distributed matrix multiplication with MPI\n");
        printf("Matrix size: %d x %d * %d x %d, processes: %d\n\n", n, n, n, n, size);
        if (n <= MAX_PRINT) {
            print_matrix("Matrix A", A, n, n);
            print_matrix("Matrix B", B, n, n);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    MPI_Bcast(B, n * n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(A, sendcounts, displs, MPI_INT,
                 A_part, my_rows * n, MPI_INT, 0, MPI_COMM_WORLD);

    multiply_rows(A_part, B, C_part, my_rows, n);

    MPI_Gatherv(C_part, my_rows * n, MPI_INT,
                C, recvcounts, rdispls, MPI_INT, 0, MPI_COMM_WORLD);

    double t_parallel = MPI_Wtime() - t_start;

    for (int r = 0; r < size; r++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (r == rank && my_rows > 0)
            printf("Rank %d computed rows %d to %d\n",
                   rank, displs[rank] / n, displs[rank] / n + my_rows - 1);
        fflush(stdout);
    }

    if (rank == 0) {
        if (n <= MAX_PRINT) print_matrix("Result matrix C = A x B", C, n, n);

        int *Cser = malloc(n * n * sizeof(int));
        double t0 = MPI_Wtime();
        multiply_rows(A, B, Cser, n, n);
        double t_serial = MPI_Wtime() - t0;

        int ok = 1;
        for (int i = 0; i < n * n; i++)
            if (C[i] != Cser[i]) { ok = 0; break; }

        printf("\nPerformance Results\n-------------------\n");
        printf("Parallel time (MPI) : %.6f seconds\n", t_parallel);
        printf("Serial time (check) : %.6f seconds\n", t_serial);
        printf("Verification        : %s\n", ok ? "PASSED (matches serial result)" : "FAILED");

        free(A); free(C); free(Cser);
    }

    free(B); free(A_part); free(C_part);
    free(sendcounts); free(displs); free(recvcounts); free(rdispls);

    MPI_Finalize();
    return 0;
}
