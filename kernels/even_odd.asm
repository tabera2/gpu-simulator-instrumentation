tidx r1
li r2, 1
and r3, r1, r2
setlt p0, r3, r2
branch p0, odd, done
nop
nop
nop
nop
jump done
odd:
nop
nop
nop
nop
done:
exit
