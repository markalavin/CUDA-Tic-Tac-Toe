// GameLogic.cu
///////////////////////////////////////////////////////////////////////////////////////////////////

#include "cudaHelper.cuh"
#include "GameLogic.cuh"
#include <stdio.h>
#include <tuple>
#include "Board.cuh"
#include <utility>    // For std::pair
#include <vector>     // For std::vector
#include <cstdlib>    // For rand, srand
#include <ctime>      // For time(NULL) - if needed for local testing/seeding

// Select which square "player", associated with LogicalGPU "gpu" puts her
// mark in, and what's the nature of the outcome for "player":
// 'W'(win), 'L'(loss), 'T'(tie) or 'C'(continue)
//
// Summary of logic:
// (1) If we find an open square such that putting a "player" mark gives
//     us three-in-a-row, we return the row and column of the open square
//     and 'W' for the outcome.
// 
// (2) If we find an open square such that putting the "opponent" (opposite
//     of "player") mark gives us three-in-a-row of the opponent, we
//     return the row and column of that open square along with 'L'.
// (3) Otherwise, return 'C' for the outcome since there was no 
//     imminent winner.	

__host__ Outcome selectMove(HostBoard host_board, char player) {
	// See whether "player" can win given the game state in "board":
	Outcome player_wins = isWinner(host_board, player);
	if (player_wins.code == 'W')
		return player_wins;
	// Heuristic:  Suppose "player" lets her "opponent" move
	// instead.  If opponent could win in that case, then we
	// instead say "player" >loses<, but 
	Outcome player_loses = isWinner(host_board, opponent(player));
	if (player_loses.code == 'W') {
		player_loses.code = 'L';
		return player_loses;
	}
	// Otherwise, see if *any* move is possible
	pair<int,int> empty = findEmptySquare(host_board);
	if (empty.first < 0 )
		return Outcome(-1, -1, 'T');   // Board full, it's a Tie
	// Otherwise, play must continue
	else
		return Outcome(empty.first, empty.second, 'C');
}
// Returns an "Outcome" object that consists of three members:  row, column and code;
// "code", a char, can be 'W' ("player" is a winner if it selects square (row,column),
// 'L' (opponent of "player" would win if it were moving this turn)
// Version of function supplied by Google Gemini:
__host__ Outcome isWinner(HostBoard host_board, char player) {
	// ### Hardwired numbers should be parameterized to allow playing
	// ### on arbitrary-sized boards:
	int blocksPerGrid = 1, threadsPerBlock = 9;    // ### 
	HostResults host_results;

	// 0. Transfer "host_board" to "device_board":
	DeviceBoard device_board;
	CHECK_CUDA( cudaMemcpy(device_board.data(), host_board.data(), 3 * 3 * sizeof(char),
				cudaMemcpyHostToDevice ) );
	// 0.5:  Set up device array to hold boolean outcome of "isWinnerAt":
	DeviceResults device_results;
	// 1. Launch the kernel on the device (###)
	isWinnerAt<<<blocksPerGrid,threadsPerBlock>>>(device_board, player, device_results);
	// 2. Synchronize (Wait for the kernel to complete)
	cudaDeviceSynchronize();
	// 3. Copy the results from Device memory to Host memory
	// Host array to hold the results copied back from the device
	cudaMemcpy(host_results.data(), device_results.data(), 9 * sizeof(bool), cudaMemcpyDeviceToHost);
	// 4. Access the host array (host_results)
	for (int row = 0; row < 3; row++)
		for (int col = 0; col < 3; col++)
			if (host_results.data()[row * 3 + col] == true )
				return Outcome(row, col, 'W');
	// No winner...

	return Outcome(-1, -1, '?');
}

// Called from isWinner function once per square of the board, which determines
// whether that (empty) square would be a winner for "player".  The result of
// that is put in the "device_results" array entry for that square.

__global__ void isWinnerAt( DeviceBoard deviceBoard, char player, DeviceResults device_results ) {

	int square_index = blockIdx.x * blockDim.x + threadIdx.x;
	if (square_index >= 3 * 3)   // Check we're not in "warp padding"
		return;

	device_results.data_ptr[square_index] = false;    // Start out assuming answer is "false"

	// First check that square[square_index] is currently EMPTY ('-'); if not, this square
	// isn't a winner:
	if (deviceBoard.data_ptr[square_index] != EMPTY)
		return;

	// Calculate the board coordinates (row, col) for square for this thread:
	int my_row = square_index / 3, my_col = square_index % 3;

	// See whether row "my_row" could become three-in-a-row:
	bool in_a_row = true;
	for (int col = 0; in_a_row && col < 3; col++)
		if (col != my_col && deviceBoard.data_ptr[3 * my_row + col] != player) {
			in_a_row = false;
			break;
		}
	if (in_a_row) {
		device_results.data_ptr[square_index] = true;
		return;
	}

	// See whether col "col" is three-in-a-column
	bool in_a_col = true;
	for (int row = 0; in_a_col && row < 3; row++)
		if (row != my_row && deviceBoard.data_ptr[3 * row + my_col] != player) {
			in_a_col = false;
			break;
		}
	if (in_a_col) {
		device_results.data_ptr[square_index] = true;
		return;
	}

	// See whether square[my_row,my_col] is on a 

	if (!isSide(my_row, my_col)) {

		// See whether (my_row,my_col) is three-on-a (SWNE) diagonal
		bool in_swne = true;
		for (int icoord = 0; icoord < 3; icoord++) {
			// Defines coordinates for the SWNE diagonal: (0,2), (1,1), (2,0)
			int row = icoord;
			int col = 2 - icoord;

			// 1. Check if the current square in the loop is NOT the thread's square
			if (row != my_row || col != my_col) {

				char existing_mark =
					deviceBoard.data_ptr[3 * row + col];

				// 2. CRITICAL WIN CHECK: If EITHER of the other two squares 
				//    does not contain the 'player' mark, a win is impossible.
				if (existing_mark != player) {
					in_swne = false;
					break; // Exit the loop early, no win found
				}
			}
		}
		if (in_swne) {
			// If we reach here, the two other squares are marked by 'player', so it's a win.
			device_results.data_ptr[square_index] = true;
			return;
		}
		// Corrected Logic (NWSE Diagonal: (0,0), (1,1), (2,2))

		bool in_nwse = true;
		for (int icoord = 0; icoord < 3; icoord++) {
			int row = icoord;
			int col = icoord;

			// Check if the current square in the loop is NOT the thread's square (row, col)
			if (row != my_row || col != my_col) {

				char existing_mark =
					deviceBoard.data_ptr[3 * row + col];

				// CRITICAL WIN CHECK: If EITHER of the other two squares 
				// does not contain the 'player' mark, a win is impossible.
				if (existing_mark != player) {
					in_nwse = false;
					break; // Exit the loop early, no win found
				}
			}
		}
		if (in_nwse) {
			// If we reach here, the two other squares are marked by 'player', so it's a win.
			device_results.data_ptr[square_index] = true;
			return;
		}
	}

	return;

}

// Return (row,column) of any random empty square, or (-1,-1) if board is full:
#include <utility>    // For std::pair
#include <vector>     // For std::vector
#include <cstdlib>    // For rand, srand
#include <ctime>      // For time(NULL) - if needed for local testing/seeding

// Assuming HostBoard and your definitions are available
// ...

__host__ std::pair<int, int> findEmptySquare(HostBoard host_board) {

	// 1. Collect all available 1D indices (0-8)
	std::vector<int> available_moves;

	for (int i = 0; i < 9; ++i) {
		if (host_board.data_ptr[i] == '-') {
			available_moves.push_back(i);
		}
	}

	// 2. Check for the Tie condition
	if (available_moves.empty()) {
		// No empty square found, return the sentinel value (-1, -1)
		return std::pair<int, int>(-1, -1);
	}

	// 3. Select a random move from the collected list
	// Get the size of the list of possible moves
	size_t num_moves = available_moves.size();

	// Generate a random index for the list (from 0 up to num_moves - 1)
	int random_list_index = rand() % num_moves;

	// Get the selected 1D board index (0-8)
	int selected_board_index = available_moves[random_list_index];

	// 4. Convert and Return
	int row = selected_board_index / 3;
	int col = selected_board_index % 3;

	return std::pair<int, int>(row, col);
}