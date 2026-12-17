project('sirat', 'c', version: '0.1.0', license: 'GPL-3.0-or-later',
  default_options: ['c_std=gnu11', 'buildtype=release', 'b_ndebug=if-release'])

py = import('python').find_installation(pure: false)
omp = dependency('openmp', required: get_option('openmp'))
zlib = dependency('zlib')
numpy = dependency('numpy')
m = meson.get_compiler('c').find_library('m', required: false)

core = static_library('siratcore',
  files('csrc/core/abundance.c', 'csrc/core/atac.c', 'csrc/core/bucket.c', 'csrc/core/cells.c',
        'csrc/core/engine.c', 'csrc/core/fasta.c', 'csrc/core/fastq.c', 'csrc/core/fragment.c',
        'csrc/core/library.c', 'csrc/core/molecules.c', 'csrc/core/pcr.c', 'csrc/core/rdist.c',
        'csrc/core/reads.c', 'csrc/core/sequencer.c', 'csrc/core/util.c', 'csrc/core/xoshiro.c'),
  include_directories: include_directories('csrc/core', 'csrc/rmath'),
  dependencies: [omp, zlib, m],
  gnu_symbol_visibility: 'hidden',
  pic: true)

rmath = static_library('rmath',
  files('csrc/rmath/rng.c', 'csrc/rmath/arith.c', 'csrc/rmath/warn.c',
        'csrc/rmath/nmath/bd0.c', 'csrc/rmath/nmath/chebyshev.c', 'csrc/rmath/nmath/cospi.c', 'csrc/rmath/nmath/d1mach.c', 'csrc/rmath/nmath/dgamma.c',
        'csrc/rmath/nmath/dlnorm.c', 'csrc/rmath/nmath/dnorm.c', 'csrc/rmath/nmath/dpois.c', 'csrc/rmath/nmath/fmax2.c', 'csrc/rmath/nmath/fmin2.c',
        'csrc/rmath/nmath/fsign.c', 'csrc/rmath/nmath/gamma.c', 'csrc/rmath/nmath/i1mach.c', 'csrc/rmath/nmath/imax2.c', 'csrc/rmath/nmath/imin2.c',
        'csrc/rmath/nmath/lgamma.c', 'csrc/rmath/nmath/lgammacor.c', 'csrc/rmath/nmath/pbeta.c', 'csrc/rmath/nmath/pbinom.c',
        'csrc/rmath/nmath/pgamma.c', 'csrc/rmath/nmath/plogis.c', 'csrc/rmath/nmath/pnorm.c', 'csrc/rmath/nmath/polygamma.c', 'csrc/rmath/nmath/qbinom.c',
        'csrc/rmath/nmath/qnorm.c', 'csrc/rmath/nmath/rbinom.c', 'csrc/rmath/nmath/rchisq.c', 'csrc/rmath/nmath/rexp.c', 'csrc/rmath/nmath/rgamma.c',
        'csrc/rmath/nmath/rnorm.c', 'csrc/rmath/nmath/rpois.c', 'csrc/rmath/nmath/runif.c', 'csrc/rmath/nmath/sexp.c', 'csrc/rmath/nmath/snorm.c',
        'csrc/rmath/nmath/stirlerr.c', 'csrc/rmath/nmath/toms708.c'),
  include_directories: include_directories('csrc/rmath'),
  dependencies: [m],
  gnu_symbol_visibility: 'hidden',
  pic: true)

py.extension_module('_core',
  files('csrc/python/module.c', 'csrc/python/py_core.c', 'csrc/python/py_rmath.c'),
  include_directories: include_directories('csrc/core', 'csrc/rmath'),
  link_with: [core, rmath],
  dependencies: [omp, zlib, numpy, m],
  gnu_symbol_visibility: 'hidden',
  install: true,
  subdir: 'sirat')

install_subdir('sirat', install_dir: py.get_install_dir(), exclude_directories: ['__pycache__'])
