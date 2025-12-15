// Board.cu
/////////////////////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include "board.cuh"

// each character is "X", "O" or "-"

HostBoard checkerboard() {
	HostBoard host_board;
	// Make checkerboard pattern "_board":
	for (int row = 0; row < 3; row++)
		for (int col = 0; col < 3; col++)
			host_board.data_ptr[ 3 * row + col ] = (row + col) % 2 == 1 ? 'X' : 'O';
	printBoard("checkerBoard", host_board);
	return host_board;
}
