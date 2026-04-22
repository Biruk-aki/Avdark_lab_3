/**
 * Gauss-Seidel implementation using pthreads.
 *
 *
 * Course: Advanced Computer Architecture, Uppsala University
 * Course Part: Lab assignment 3
 *
 * Original author: Frédéric Haziza <daz@it.uu.se>
 * Heavily modified by: Andreas Sandberg <andreas.sandberg@it.uu.se>
 *
 */

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "gs_interface.h"

/**
 * Tell the startup code that we want run in parallel mode.
 */
const int gsi_is_parallel = 1;

/**
 * Thread data structure passed to the thread entry function.
 */
typedef struct {
        int thread_id;
        pthread_t thread;

        double error;

        /* TASK: Do you need any thread local state for synchronization? */
        /* Padding to prevent False Sharing */
        /* A cache line is typically 64 bytes. 
           We add a buffer so this struct is at least 64 bytes. */
        char padding[64];
} thread_info_t;

/** Define to enable debug mode */
#define DEBUG 0 /* 1 */

/** Debug output macro. Only active when DEBUG is non-0 */
#define dprintf(...)                            \
        if (DEBUG)                              \
                fprintf(stderr, __VA_ARGS__)

/** Vector with information about all active threads */
thread_info_t *threads = NULL;
pthread_barrier_t iteration_barrier;
volatile int *iteration_progress;

/** The global error for the last iteration */
static double global_error;



void
gsi_init()
{
        gs_verbose_printf("\t****  Initializing the  environment ****\n");

        threads = (thread_info_t *)malloc(gs_nthreads * sizeof(thread_info_t));
        if (!threads) {
                fprintf(stderr,
                        "Failed to allocate memory for thread information.\n");
                exit(EXIT_FAILURE);
        }

        /* Initialize global_error to something larger than the
         * tolerance to get the algorithm started */
        global_error = gs_tolerance + 1;

        /* TASK: Initialize global variables here */

        iteration_progress = malloc(gs_nthreads * sizeof(int));

        //initialize the barrier to wait for all threads after each iteration
        pthread_barrier_init(&iteration_barrier, NULL, gs_nthreads);
global_error = gs_tolerance + 1;

// create a progress counter for every thread to track their progress in the iteration
iteration_progress = (int *)malloc(gs_nthreads * sizeof(int));
for (int i = 0; i < gs_nthreads; i++) {
        iteration_progress[i] = 0;

}}

void
gsi_finish()
{
        gs_verbose_printf("\t****  Cleaning environment ****\n");

        /* TASK: Be nice and cleanup the stuff you initialized in
         * gsi_init()
         */
        pthread_barrier_destroy(&iteration_barrier);

        if (threads)
                free(threads);
}

static void
thread_sweep(int tid, int iter, int lbound, int rbound)
{
        threads[tid].error = 0.0;

        for (int row = 1; row < gs_size - 1; row++) {
                dprintf("%d: checking wait condition\n"
                        "\titeration: %i, row: %i\n",
                        tid,
                        iter, row);

                /* TASK: Wait for data to be available from the thread
                 * to the left */
                if(tid > 0){
                        while(iteration_progress[tid-1] < row){
                                //wait for the thread to the left to finish the current row
                                // Busy wait or use a condition variable.
                        }
                }

                dprintf("%d: Starting on row: %d\n", tid, row);

                /* Update this thread's part of the matrix */
                
                for (int col = lbound; col < rbound; col++) {
                        double new_value = 0.25 * (
                                gs_matrix[GS_INDEX(row + 1, col)] +
                                gs_matrix[GS_INDEX(row - 1, col)] +
                                gs_matrix[GS_INDEX(row, col + 1)] +
                                gs_matrix[GS_INDEX(row, col - 1)]);
                        threads[tid].error +=
                                fabs(gs_matrix[GS_INDEX(row, col)] - new_value);
                        gs_matrix[GS_INDEX(row, col)] = new_value;
                }

                /* TASK: Tell the thread to the right that this thread
                 * is done with the row */
                iteration_progress[tid] = row;

                dprintf("%d: row %d done\n", tid, row);
        }

}

/**
 * Computing routine for each thread
 */
static void *
thread_compute(void *_self)
{
        thread_info_t *self = (thread_info_t *)_self;
        const int tid = self->thread_id;

        int lbound = 0, rbound = 0;

        /* TASK: Compute bounds for this thread */

        int column_per_thread = (gs_size - 2) / gs_nthreads;

        // Start at 1 (to skip the boundary) + (thread id * chunk size)
        lbound = 1 + tid * column_per_thread;

        // End at lbound + chunk size
        // Note: For the last thread, we ensure it reaches gs_size - 1
        rbound = (tid == gs_nthreads - 1) ? (gs_size - 1) : (lbound + column_per_thread);

        gs_verbose_printf("%i: lbound: %i, rbound: %i\n",
                          tid, lbound, rbound);

        for (int iter = 0;
             iter < gs_iterations && global_error > gs_tolerance;
             iter++) {
                dprintf("%i: Starting iteration %i\n", tid, iter);

                thread_sweep(tid, iter, lbound, rbound);

                // Barrier 1: wait for all thread to finish the math
                pthread_barrier_wait(&iteration_barrier);

                /* TASK: Update global error */
                /* Note: The reduction should only be done by one
                 * thread after all threads have updated their local
                 * errors */
                /* Hint: Which thread is guaranteed to complete its
                 * sweep last? */

                //one thread updates the global error after all threads have finished their sweep
                if(tid==0){
                        double total_error = 0.0;
                        for(int i = 0; i < gs_nthreads; i++){
                                total_error += threads[i].error;
                        }
                        global_error = total_error;

                }

                dprintf("%d: iteration %d done\n", tid, iter);

                /* TASK: Iteration barrier */
                //barrier2: wait for the thread that updates the global error to finish before starting the next iteration
                pthread_barrier_wait(&iteration_barrier);

                //reset the progress counter for the next iteration
iteration_progress[tid] = 0;

//barrier3: wait for all threads to reset their progress counter before starting the next iteration
        pthread_barrier_wait(&iteration_barrier); 
        // One more barrier to make sure everyone reset
        }

        gs_verbose_printf(
                "\t****  Thread %d done after %d iterations ****\n",
                tid, gs_iterations);

        return NULL;
}

/**
 * Parallel implementation of the GS algorithm. Called from
 * gs_common.c to start the solver.
 */
void
gsi_calculate()
{
        int err;

        for (int t = 0; t < gs_nthreads; t++) {
                gs_verbose_printf("\tSpawning thread %d\n",t);

                threads[t].thread_id = t;
                err = pthread_create(&threads[t].thread, NULL,
                                     thread_compute, &threads[t]);
                if (err) {
                        fprintf(stderr,
                                "Error: pthread_create() failed: %d, "
                                "thread %d\n",
                                err, t);
                        exit(EXIT_FAILURE);
                }
        }
  
        /* Calling pthread_join on a thread will block until the
         * thread terminates. Since we are joining all threads, we
         * wait until all threads have exited. */
        for (int t = 0; t < gs_nthreads; t++) {
                err = pthread_join(threads[t].thread, NULL);
                if (err) {
                        fprintf(stderr,
                                "Error: pthread_join() failed: %d, "
                                "thread %d\n",
                                err, t);
                        exit(EXIT_FAILURE);
                }
        }

        if (global_error <= gs_tolerance) {
                printf("Solution converged!\n");
        } else {
                printf("Reached maximum number of iterations. Solution did "
                       "NOT converge.\n");
                printf("Note: This is normal if you are using the "
                       "default settings.\n");
        }
}

/*
 * Local Variables:
 * mode: c
 * c-basic-offset: 8
 * indent-tabs-mode: nil
 * c-file-style: "linux"
 * End:
 */
