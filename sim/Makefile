# Step 4: build artifacts/libprobe_sim.dylib on macOS or libprobe_sim.so
# on Linux from rtl/streaming_probe.sv and sim/sim_bridge.cpp.
#
#   make        build the library
#   make test   build and run the 10,000-vector checkpoint
#   make clean  remove generated files and the built library

MKDIR  := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
ROOT   := $(abspath $(MKDIR)/..)
VROOT  := $(shell verilator --getenv VERILATOR_ROOT)
OBJDIR := $(ROOT)/sim/obj_dir
UNAME  := $(shell uname -s)

ifeq ($(UNAME),Darwin)
  LIBEXT := dylib
  LDOPTS := -dynamiclib
else
  LIBEXT := so
  LDOPTS := -shared
endif

PY := $(shell [ -x $(ROOT)/.venv/bin/python ] && echo $(ROOT)/.venv/bin/python || echo python3)

CXX      ?= c++
CPPFLAGS := -DVL_TIME_CONTEXT -I$(VROOT)/include -I$(OBJDIR)
CXXFLAGS ?= -O2 -std=gnu++17 -fPIC -Wall
MODEL_MK := $(OBJDIR)/Vstreaming_probe.mk
ARCHIVES := $(OBJDIR)/.probe_archives.stamp
BRIDGE_O := $(OBJDIR)/sim_bridge.o
LIB      := $(ROOT)/artifacts/libprobe_sim.$(LIBEXT)

.PHONY: all test clean
all: $(LIB)

# Verilator puts -CFLAGS in its generated makefile. The model, its runtime,
# and this bridge must all use the same time-context setting.
$(MODEL_MK): $(ROOT)/rtl/streaming_probe.sv $(ROOT)/rtl/probe_weights.vh
	verilator --cc -I$(ROOT)/rtl -CFLAGS -DVL_TIME_CONTEXT \
	  $(ROOT)/rtl/streaming_probe.sv --top-module streaming_probe --Mdir $(OBJDIR)

# Let Verilator compile its own generated model and runtime with its own
# dependency rules. The stamp also works with older macOS make versions.
$(ARCHIVES): $(MODEL_MK)
	$(MAKE) -C $(OBJDIR) -f Vstreaming_probe.mk \
	  libVstreaming_probe.a libverilated.a
	@touch $@

$(BRIDGE_O): $(ROOT)/sim/sim_bridge.cpp $(MODEL_MK)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(LIB): $(BRIDGE_O) $(ARCHIVES)
	@mkdir -p $(ROOT)/artifacts
	$(CXX) $(LDOPTS) -o $@ $(BRIDGE_O) \
	  $(OBJDIR)/libVstreaming_probe.a $(OBJDIR)/libverilated.a -pthread

test: $(LIB)
	$(PY) $(ROOT)/sim/test_probe.py

clean:
	rm -rf $(OBJDIR)
	rm -f $(ROOT)/artifacts/libprobe_sim.dylib $(ROOT)/artifacts/libprobe_sim.so
