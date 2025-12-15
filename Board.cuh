// Board.cuh
///////////////////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <stdio.h>
#include "cudaHelper.cuh"

// each character is "X", "O" or "-"
#define EMPTY ((const char)'-')

class HostBoard : public HostArray< char, 3 * 3 > {
public:
	char square(int row, int col) { return HostArray::data_ptr[row * 3 + col]; }
};

class DeviceBoard : public DeviceArray< char, 3 * 3 > {
public:
	char square(int row, int col) { return DeviceArray::data_ptr[row * 3 + col]; }
};

// Represents a 3x3 boolean corresponding to a board

class HostResults : public HostArray< bool, 3 * 3 > {
public:
	// ### bool& square(int row, int col) { return HostArray::data_ptr[row * 3 + col]; }
};

class DeviceResults : public DeviceArray< bool, 3 * 3 > {
public:
	// ### bool& square(int row, int col) { return DeviceArray::data_ptr[row * 3 + col]; }
};

// The board is three rows by three columns; each square's contents
// is represented by a character 'X', 'O', or '-'.

__host__ inline void printBoard(const char* title, HostBoard host_board) {
	printf("Board %s \n", title );
	const char* row_sep = "";
	for (int row = 0; row < 3; row++) {
		char col_sep = ' ';
		printf("%s\n", row_sep);
		for (int col = 0; col < 3; col++) {
			printf("%c %c ", col_sep, host_board.square(row, col));
			col_sep = '|';
		}
		printf("\n");
		row_sep = " ---+---+---\n";
	}
}

__host__ __device__ inline char opponent(char player) { return player == 'X' ? 'O' : 'X'; }
HostBoard checkerboard();

// Return "true" iff "row", "col" is a side square, not on a diagonal:
__host__ __device__ bool inline isSide(int row, int col) {
	return !((row == col) || (row == 2 - col));
}
/*
cudaError_t copyDeviceBoardToHostBoard(DeviceBoard& device_board, HostBoard& host_board) {
	cudaMemcpy(host_board.data_ptr, device_board.data_ptr, 3 * 3 * sizeof(char),
		cudaMemcpyDeviceToHost);
	return cudaGetLastError();
}

cudaError_t copyHostBoardToDevice(HostBoard& host_board, DeviceBoard& device_board) {
	cudaMemcpy(device_board.data_ptr, host_board.data_ptr, 3 * 3 * sizeof(char),
		cudaMemcpyHostToDevice);
	return cudaGetLastError();
}
*/