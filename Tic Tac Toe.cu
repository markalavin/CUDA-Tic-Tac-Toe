// Tic Tac Toe.cu
///////////////////////////////////////////////////////////////////////////////////////////////////
#include "cudaHelper.cuh"
#include <stdio.h>
#include <tuple>
#include "Board.cuh"
#include "GameLogic.cuh"
#include <string>

// Forward declaration:
__host__ void ticTacToe();

int main(int argc, char* argv[]) {
	printf("Starting Competing One GPU Tic Tac Toe '%s'\n", argv[ 0 ] );
	ticTacToe();
	return 0;
}

__host__ void ticTacToe() {

	// Create host-side board, representing the contents of the 3x3 board,
	// initialized with all empty squares ('-'):
	HostBoard host_board;
	for (int i = 0; i < 9; i++)
		host_board.data_ptr[i] = '-';
/*
	host_board.data_ptr = { "XOX"
							"XXO"
							"-XX" };
*/
	// Seed random number generator used to select among empty squares:
	srand(time(NULL));

	// One pass through the following loop for each by "player":
	char player = 'X';
	while ( true ) {
		printBoard("host_board", host_board);
		// Do the actual work:  Select which square "playerGPU" places her
		// mark in, and what's the nature of the "outcome" for "player":
		// 'W', 'L', 'T' or 'C'
		Outcome outcome = selectMove(host_board, player);
		printf("Player %c selects square %d, %d for a %c\n", 
			player, outcome.row, outcome.col, outcome.code );
		if (outcome.code == 'W') {
			// Make the move:
			host_board.data_ptr[3 * outcome.row + outcome.col] = player;
			break;
		}
		else if (outcome.code == 'L') {  // Means "player" should block:
			// Make the move:
			host_board.data_ptr[3 * outcome.row + outcome.col] = player;
		}
		else if (outcome.code == 'T')
			break; // No move to make
		else if (outcome.code == 'C' )
			// Make the move:
			host_board.data_ptr[3 * outcome.row + outcome.col] = player;
		// Flip players for next move:
		player = (player == 'X' ? 'O' : 'X');
	}
	printBoard("final host_board", host_board);
}
