# Real designs used for training windows

Gate-level netlists (`.bench`, gzipped) used by `ghostgate.realdesigns`. Made with yosys
(`abc -g AND,NAND,OR,NOR,XOR,XNOR`); flip-flops are cut into pseudo inputs/outputs when loaded.

* `csaw_*`: modules from the CSAW'26 AI Hardware Attack finals challenges
  (https://github.com/KennethLei1492/Final-CSAW-2026-Documentation): Challenge 1 crypto core,
  Challenge 2 Ascon engine / SPI peripheral / I2C EEPROM loader, Challenge 3 FIR audio filter.
* `epfl_*`: the EPFL Combinational Benchmark Suite (https://github.com/lsils/benchmarks), MIT
  license, reproduced below. `hyp`, `div`, `sqrt` and `square` are left out (too slow to synthesize).
* `probes/`: whole designs for the `real_eval` monitor. `csaw_c1_crypto_core_trojan` is the Challenge 1
  core with its real trojan; its `.truth` file lists the trojan's gates.

Held out of training by default (`--real-holdout`): `csaw_c1_*`, `epfl_i2c`, `epfl_max`.

## EPFL benchmarks license

MIT License

Copyright (c) 2018 

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
