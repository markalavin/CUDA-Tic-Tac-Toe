// GameLogic.cuh
///////////////////////////////////////////////////////////////////////////////////////////////////

#pragma once

#include "cudaHelper.cuh"
#include <utility>
#include "Board.cuh"

class Outcome {
public:
	int row;
	int col;
	char code;
	Outcome(int row, int col, char code) : row(row), col(col), code(code) {}
};

__host__ bool gameOver(HostBoard host_board);
__host__ char anyWinner(HostBoard host_board);
__host__ Outcome selectMove(HostBoard host_board, char player);
__host__ Outcome isWinner(HostBoard host_board, char player);
__global__ void isWinnerAt(DeviceBoard device_board, char player, DeviceResults device_results);
__host__ pair<int,int> findEmptySquare(HostBoard host_board);
