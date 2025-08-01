
// This code demonstrates a GPU-friendsly implementation of Boolean resubstitution 

// Each of the M resub problems is solved by finding a minimal subset of K out of D divisors
// which can express the value of the given N-variable incompletely specified function

// In this code, we fix the value of D = 30 and K <= 4 while allowing M and N to be controled by the user

// Under these conditions, each resub problem can be represented as an array of 
// 2^N 32-bit unsigned integers, in which the first N bits represent a minterm
// in terms of the N primary inputs, the last 2 bits (the 30th bit and the 31th bit)
// represent the offset and the onset of the function, while the remaining bits
// represent the values of the optional D-N boolean divisors.  If a particular problem 
// has fewer than D-N divisors, the corresponding values should be 0.

// To try the code, please run:  gcc resub_gpu.c -o resub_gpu  && ./resub_gpu -M 10 -N 5

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <time.h>
#include "cuda_utils.cuh"

// Generate 2^N random 32-bit unsigned integers with the first N bits being the binary 
// index of a number while the last 2 bits are mutually exclusive (offset and onset do not overlap)
void generate_resub_instance(uint32_t *array, int N) {
    int size = 1 << N;
    for (int i = 0; i < size; i++) {
        uint32_t random_part = (rand() << 16) ^ rand();
        uint32_t mask_divs = ~(((1 << N) - 1) | (3 << 30));
        uint32_t last_bits = (rand() % 3) << 30;
        array[i] = last_bits | (random_part & mask_divs) | (i & ((1 << N) - 1));
    }
}
void print_resub_instance(uint32_t *array, int N) {
    int size = 1 << N;
    for (int i = 0; i < size; i++, printf("\n"))
        for (int b = 0; b < 32; b++)
            printf( "%d", (array[i] >> b) & 1 );
}
// Generate M resub problems
uint32_t * generate_resub_data(int M, int N) {
    uint32_t * array = (uint32_t *)malloc((M * (1 << N)) * sizeof(uint32_t));
    if ( array == NULL ) return NULL;
    for (int m = 0; m < M; m++)
        generate_resub_instance( array + m*(1 << N), N );
    printf( "Printing the first (out of M=%d) (N=%d)-variable problems for illustration:\n", M, N );
    print_resub_instance(array, N);
    return array;
}

// transpose
#define word uint32_t
#define word_width 32
void print_resub_instance_t(word **array, int N, int D) {
  int size = 1 << N;
  int nWords = size / word_width + (int)(size < word_width);
  for (int i = 0; i < (D + 2); i++)
    for (int j = 0; j < nWords; j++, printf("\n"))
      for (int k = 0; k < word_width; k++)
	printf( "%d", (array[i][j] >> k) & 1);
}

word ** transpose_resub_data( uint32_t * problems, int M, int N, int D ) {
  word ** problems_t = (word **)malloc(M * (D + 2) * sizeof(word *));
  int size = 1 << N;
  int nWords = size / word_width + (int)(size < word_width);
  for(int i = 0; i < M * (D + 2); i++)
    problems_t[i] = (word *)malloc(nWords * sizeof(word));
  for(int k = 0; k < M; k++)
    for(int j = 0; j < size; j++)
      for(int i = 0; i < (D + 2); i++)
	problems_t[k * (D + 2) + i][j / word_width] |= (word)((problems[k * size + j] >> i) & 1) << (j % word_width);
  printf( "Printing the first (out of M=%d) (N=%d)-variable problems for illustration:\n", M, N );
  print_resub_instance_t(problems_t, N, D);
  return problems_t;
}

// Here we check if the subset of variables represented by var_mask leads to a valid resubstitution
// For this we compare values of variables belonging to the given subset to see if the same values 
// appear in both the on-set and the off-set of the function (this is the expensive quadratic search!)
int solve_resub_overlap_t(int i, int j, int k, int l, word **tabs, int size) 
{
    uint32_t res = ((1U << i) | (1U << j) | (1U << k) | (1U << l)); // assum resub is possible with the given mask
    word qs[32] = {0};
    int n_divs = 30;
    for (int h = 0; h * word_width < size; h++) {
        word t_i = tabs[i][h];
	word t_j = tabs[j][h];
	word t_k = tabs[k][h];
	word t_l = tabs[l][h];
	word t_off = tabs[n_divs][h];
	word t_on = tabs[n_divs+1][h];

	qs[0]  |=  (t_off &  t_i &  t_j) & ( t_k &  t_l);
	qs[1]  |=  (t_on  &  t_i &  t_j) & ( t_k &  t_l);
	qs[2]  |=  (t_off & ~t_i &  t_j) & ( t_k &  t_l);
	qs[3]  |=  (t_on  & ~t_i &  t_j) & ( t_k &  t_l);
	qs[4]  |=  (t_off &  t_i & ~t_j) & ( t_k &  t_l);
	qs[5]  |=  (t_on  &  t_i & ~t_j) & ( t_k &  t_l);
	qs[6]  |=  (t_off & ~t_i & ~t_j) & ( t_k &  t_l);
	qs[7]  |=  (t_on  & ~t_i & ~t_j) & ( t_k &  t_l);
	qs[8]  |=  (t_off &  t_i &  t_j) & (~t_k &  t_l);
	qs[9]  |=  (t_on  &  t_i &  t_j) & (~t_k &  t_l);
	qs[10] |=  (t_off & ~t_i &  t_j) & (~t_k &  t_l);
	qs[11] |=  (t_on  & ~t_i &  t_j) & (~t_k &  t_l);
	qs[12] |=  (t_off &  t_i & ~t_j) & (~t_k &  t_l);
	qs[13] |=  (t_on  &  t_i & ~t_j) & (~t_k &  t_l);
	qs[14] |=  (t_off & ~t_i & ~t_j) & (~t_k &  t_l);
	qs[15] |=  (t_on  & ~t_i & ~t_j) & (~t_k &  t_l);
	qs[16] |=  (t_off &  t_i &  t_j) & ( t_k & ~t_l);
	qs[17] |=  (t_on  &  t_i &  t_j) & ( t_k & ~t_l);
	qs[18] |=  (t_off & ~t_i &  t_j) & ( t_k & ~t_l);
	qs[19] |=  (t_on  & ~t_i &  t_j) & ( t_k & ~t_l);
	qs[20] |=  (t_off &  t_i & ~t_j) & ( t_k & ~t_l);
	qs[21] |=  (t_on  &  t_i & ~t_j) & ( t_k & ~t_l);
	qs[22] |=  (t_off & ~t_i & ~t_j) & ( t_k & ~t_l);
	qs[23] |=  (t_on  & ~t_i & ~t_j) & ( t_k & ~t_l);
	qs[24] |=  (t_off &  t_i &  t_j) & (~t_k & ~t_l);
	qs[25] |=  (t_on  &  t_i &  t_j) & (~t_k & ~t_l);
	qs[26] |=  (t_off & ~t_i &  t_j) & (~t_k & ~t_l);
	qs[27] |=  (t_on  & ~t_i &  t_j) & (~t_k & ~t_l);
	qs[28] |=  (t_off &  t_i & ~t_j) & (~t_k & ~t_l);
	qs[29] |=  (t_on  &  t_i & ~t_j) & (~t_k & ~t_l);
	qs[30] |=  (t_off & ~t_i & ~t_j) & (~t_k & ~t_l);
	qs[31] |=  (t_on  & ~t_i & ~t_j) & (~t_k & ~t_l);
    }
    for (int h = 0; h < 16; h++) {
        int fail = ((qs[2*h] != 0) && (qs[2*h+1] != 0));
	res = fail ? 0 : res; // resub fails
    }
    return res;
}
uint32_t solve_resub_one_t(int K, word **problem, int size) {
    uint32_t res = 0, temp;
    assert( K == 4 );
    /*
    for (int i = 0; i < 30; i++, res = res ? res : temp)
        temp = solve_resub_overlap(1U << i, problem, size);
    for (int i = 0; i < 30; i++)
        for (int j = i + 1; j < 30; j++, res = res ? res : temp)
            temp = solve_resub_overlap((1U << i) | (1U << j), problem, size);
    for (int i = 0; i < 30; i++) 
        for (int j = i + 1; j < 30; j++) 
            for (int k = j + 1; k < 30; k++, res = res ? res : temp) 
                temp = solve_resub_overlap((1U << i) | (1U << j) | (1U << k), problem, size);
    */
    for (int i = 0; i < 30; i++) 
        for (int j = i + 1; j < 30; j++) 
            for (int k = j + 1; k < 30; k++) 
                for (int l = k + 1; l < 30; l++, res = res ? res : temp) 
		    temp = solve_resub_overlap_t(i, j, k, l, problem, size);
    return res;
}

uint32_t * solve_resub_problems_t( word ** problems, int M, int N, int K, int D )
{
    uint32_t * solutions = (uint32_t *)malloc(M * sizeof(uint32_t));
    if ( solutions == NULL ) return NULL; 
    for (int m = 0; m < M; m++)
        solutions[m] = solve_resub_one_t( K, problems + m*(1 << N), 1 << N );
    return solutions;
}
    
int main( int argc, char ** argv ) {

    int M = 10;
    int N =  5;
    int D = 30;
    int K =  4;

    if ( argc == 1 ) {
        printf( "usage:  %s -M <prolem_count> -N <variable_count> -D <divisor_count> -K <max_solution_size>\n", argv[0] );
        printf( "                   this program solves a set of randomly-generated resubstition problems\n" );
        printf( "      -M <num>  :  the number of problems to be solved (default = %d)\n", M );
        printf( "      -N <num>  :  the number of variables in the problems to be solved (default = %d)\n", N );
        printf( "      -D <num>  :  the maximum divisor count in the problems (default = %d)\n", D );
        printf( "      -K <num>  :  the maximum solution size (default = %d)\n", K );
        printf( "\n" );        
        printf( "                   Example: Solve 10 problems for functions with 5 variables:\n" );
        printf( "                     %s -M 10 -N 5\n", argv[0] );     
        return 1;
    }
    else {
        for ( int c = 1; c < argc; c++ ) {
          if ( argv[c][0] == '-' && argv[c][1] == 'M' )
            M = atoi(argv[++c]);
          else if ( argv[c][0] == '-' && argv[c][1] == 'N' )
            N = atoi(argv[++c]);
          else if ( argv[c][0] == '-' && argv[c][1] == 'D' )
            D = atoi(argv[++c]);                                  
          else if ( argv[c][0] == '-' && argv[c][1] == 'K' )
            K = atoi(argv[++c]);
          else {
              printf( "String \"%s\" does not look like a valid command-line option\n", argv[c] );
              break;
          }
        }
        if ( D != 30 || K != 4 ) {
            printf( "Please choose D = 30 and K = 4.\n" );
            return 1;
        }
    }

    printf( "This program solves M=%d resub problems for (N=%d)-variable functions with D=%d divisors with a solution having no more than K=%d divisors.\n", M, N, D, K);

    srand(1);
    uint32_t * problems = generate_resub_data( M, N );
    if ( problems == NULL ) {
        printf( "Failed to allocated memory.\n" );
        return 1;
    }

    word ** problems_t = transpose_resub_data( problems, M, N, D );
    if ( problems_t == NULL ) {
        printf( "Failed to allocated memory.\n" );
        return 1;
    }

    // Flatten the 2D array for GPU - this is done outside timing
    int size = 1 << N;
    int nWords = size / word_width + (size % word_width != 0 ? 1 : 0);
    int total_elements = M * (D + 2) * nWords;
    word *flat_problems = (word *)malloc(total_elements * sizeof(word));
    
    for (int m = 0; m < M; m++) {
        for (int row = 0; row < (D + 2); row++) {
            for (int word_idx = 0; word_idx < nWords; word_idx++) {
                int flat_idx = m * (D + 2) * nWords + row * nWords + word_idx;
                flat_problems[flat_idx] = problems_t[m * (D + 2) + row][word_idx];
            }
        }
    }
    
    clock_t start_time = clock();
    uint32_t * solutions = (uint32_t *)malloc(M * sizeof(uint32_t));
    solve_resub_problems_cuda( flat_problems, solutions, M, N, K, D );
    clock_t end_time = clock();
    
    free(flat_problems);    
    if ( solutions == NULL ) {
        free(problems);
        printf( "Failed to allocated memory.\n" );
        return 1;

    }

    int solved = 0;
    for ( int i = 0; i < M; i++ )
        solved += solutions[i] > 0;
    printf( "\nSolved %d (out of %d) problems.  ", solved, M );
    printf( "Solving time = %.2f sec.\n", (double)(end_time - start_time) / CLOCKS_PER_SEC );

    printf( "\nPrinting solutions:\n" );
    int first = 1;
    for ( int i = 0; i < M; i++ ) {
        printf( "Problem %3d : ", i );
        if ( solutions[i] == 0 ) {
            printf( "No solution of size %d.\n", K );
            continue;
        }
        printf( "Solution {" );
        for ( int k = 0; k < 30; k++ )
            if ( (solutions[i] >> k) & 1 )
                printf( " %d", k );
        printf( " }\n");

        // print only the first solution
        if ( first ) {
            uint32_t * prob = problems + i * (1 << N);
            for ( int m = 0; m < (1 << N); m++ ) {
                for ( int k = 0; k < 32; k++ )
                    if ( k >= 30 || ((solutions[i] >> k) & 1) )
                        printf( "%d", (prob[m] >> k) & 1 );
                    else
                        printf( "." );
                if ( (prob[m] >> 30) == 1 )
                    printf( " <= offset");
                else if ( (prob[m] >> 30) == 2 )
                    printf( " <= onset");
                printf( "\n");
            }
            first = 0;
        }
    }

    free(problems);
    free(solutions);
    return 0;
}
