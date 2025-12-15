# Introduction #
This project is a solution to a CUDA programming problem that's part of the Coursera/John Hopkins University course on CUDA.  From the online course "The goal of this assignment is to allow you to design a simple game that makes use of at least 2 GPUs as competitors. Examples are tic-tac-toe, connect 4, chess. The GPUs can employ the same or different strategies. A note is that it is possible to implement games using 2 GPU-based programs that run in different threads and use a mechanism such as lock files to allow programs to take turns.  This is not required, but would get around the single-GPU limitation in the Coursera environment."

Disclaimers:   First, this solultion was developed with extensive and very helpful consultation with Google Gemini.  Second, about the multiple GPUs.   Since my laptop only has one GPU, I initially figuered that I would define something like a "LogicalGPU" that would be implemented using a single physical GPU and swapping in/out GPU states as needed.  It got really complicated, so I decided to give up on the multiple GPU part of the assignment and instead concentrate of making use of CUDA parallelism and on the selected game -- tic-tac-toe.

# Overall Structure of the Work #
I broke the assignment down into several parts (which I didn't discover all of before I started):   First, selecting the game and devising a playing strategy, Second, identifying opportunities for parallelism in the game play, and Third, implemention the parallelized solution in CUDA/C++ on Visual Studio.
## Game and Strategy ##
I was familiar with traditional game-playing algorithms like Minimax but wanted to keep this assignment simple (it was supposed to take 4 hours, not 10 days as it turned out...), so I chose tic-tac-toe as the game (3x3 board, two players).  While it would have been possible to solve this pretty easily with Minimax, I saw that that approach, being inherently recursive, would not work well with CUDA's SPMD parallelism, so I decided on a simple (non-optimal!) strategy:
1. If the current player can win in her next move, take it and win the game.
2. If the >opponent< could win in his next move, the player should take it pre-emptively.
3. Otherwise take any open square, randomly.
The last feature in particular means there's some interesting play.
## Opportunities for Parallelism ##
Another reason for avoiding the subproblem of using or simulating muliple GPUs is that tic-tac-toe, like most two-player games, simply alternates moves between the players and, except for the board state, there's no communication between the two players.  So, where could parallelism be exploited.  In my non-optimal strategy, the approach for each player's move is that she would look at all the squares on the board to decide which one to mark, using the first part of the strategy above.  It turns out that those decisions can be made *in parallel*, so for tic-tac-toe, there are nine such decisions that we can send to the GPU for evaulation.
## CUDA/C++ Implementation ##
We have gotten to the crux of the CUDA programming problem:   Creating a kernel function (I called it `isWinnerAt`) that would be invoked once per board square and would "return" a boolean indicating whether the respective square would be a winner for the player.  The actual CUDA-fication was the tough part (as one might expect for a CUDA newbie):  In the end, I too the following approach:
1.  I created a `HostBoard` object containing the current board state, and a `HostResults` object containing (after the kernel invocation) the boolean results for each of the nine squares.  I also defined the equivalent device-side structures `DeviceBoard` and `DeviceResults`, along with the code for converting between the Host- and Device-side structures (this is where I got tremendous help from Gemini).
2.  The top-level function, which contains the "move loop" is in `TicTacToe.cu`; the file `gameLogic.cu/cuh` contains the rest of the logic.
3.  In particular, there is the following stack of functions:
- `selectMove(board,player)` returns the index of the square that "player" should move to, along with an outcome code -- 'W', 'L' or 'T'
- `isWinner(board,player)` determines whether there is any winning move for "player"
- `isWinnerAt(board,player,results)` is the kernel function called from a kernel invocation in `isWinner`, and determines **for each square** what its result is.  The indication of which square is being examined is conveyed by `blockIdx` and `threadIdx` as is customary for CUDA kernels.
# Result
Here is the screen output from one invocation of the program:
```
Starting Competing One GPU Tic Tac Toe 'C:\Users\marka\source\repos\Competing One GPU\x64\Debug\Competing One GPU.exe'
Board host_board

  - | - | -
 ---+---+---

  - | - | -
 ---+---+---

  - | - | -
Player X selects square 0, 2 for a C
Board host_board

  - | - | X
 ---+---+---

  - | - | -
 ---+---+---

  - | - | -
Player O selects square 2, 2 for a C
Board host_board

  - | - | X
 ---+---+---

  - | - | -
 ---+---+---

  - | - | O
Player X selects square 1, 1 for a C
Board host_board

  - | - | X
 ---+---+---

  - | X | -
 ---+---+---

  - | - | O
Player O selects square 2, 0 for a L
Board host_board

  - | - | X
 ---+---+---

  - | X | -
 ---+---+---

  O | - | O
Player X selects square 2, 1 for a L
Board host_board

  - | - | X
 ---+---+---

  - | X | -
 ---+---+---

  O | X | O
Player O selects square 0, 1 for a L
Board host_board

  - | O | X
 ---+---+---

  - | X | -
 ---+---+---

  O | X | O
Player X selects square 1, 2 for a C
Board host_board

  - | O | X
 ---+---+---

  - | X | X
 ---+---+---

  O | X | O
Player O selects square 1, 0 for a L
Board host_board

  - | O | X
 ---+---+---

  O | X | X
 ---+---+---

  O | X | O
Player X selects square 0, 0 for a L
Board host_board

  X | O | X
 ---+---+---

  O | X | X
 ---+---+---

  O | X | O
Player O selects square -1, -1 for a T
Board final host_board

  X | O | X
 ---+---+---

  O | X | X
 ---+---+---

  O | X | O

C:\Users\marka\source\repos\Competing One GPU\x64\Debug\Competing One GPU.exe (process 1072) exited with code 0 (0x0).
Press any key to close this window . . .
```
