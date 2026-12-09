# x and y live in separate simulated memory regions, initially zero.
# Store y[t] = 2*x[t] + y[t].
tidx r1
li r2, 4
mul r1, r1, r2
load r3, r1, 0
load r4, r1, 1048576
li r5, 2
fma r4, r3, r5
store r1, 1048576, r4
exit
