CXX ?= c++
CXXFLAGS ?= -O2 -g -std=c++20 -Wall -Wextra -Wshadow -Wno-missing-field-initializers
BUILD := build
SRC := src
OBJS := $(BUILD)/vk.o $(BUILD)/checkpoint.o $(BUILD)/model.o $(BUILD)/prefill.o $(BUILD)/spec.o $(BUILD)/sampler.o $(BUILD)/serve.o $(BUILD)/main.o $(BUILD)/hsa_rt.o
SHADERS := $(wildcard $(SRC)/shaders/*.comp) $(SRC)/shaders/common.glsl

all: $(BUILD)/engine $(BUILD)/spv/.stamp $(BUILD)/bench_attn $(BUILD)/bench_fa $(BUILD)/bench_gemm_vk $(BUILD)/bench_moe_vk

$(BUILD)/%.o: $(SRC)/%.cpp $(wildcard $(SRC)/*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -Ithird_party -I$(ROCR)/opt/rocm/include -c $< -o $@

$(BUILD)/engine: $(OBJS) $(BUILD)/hip/a4.hsaco $(BUILD)/hip/gemm.hsaco
	$(CXX) $(CXXFLAGS) $(OBJS) -o $@ -lvulkan $(HSA_LINK)

$(BUILD)/bench_attn: bench/bench_attn.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_fa: bench/bench_fa.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_gemm_vk: bench/bench_gemm_vk.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_moe_vk: bench/bench_moe_vk.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/spv/.stamp: $(SHADERS)
	sh $(SRC)/shaders/build.sh $(BUILD)/spv
	@touch $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean

# ---- Native gfx1103 kernels (HIP via system clang) on a local ROCr ------
ROCR := $(abspath probes/rocr-local/root)
HIPCC := clang -x hip --offload-arch=gfx1103 --offload-device-only --no-gpu-bundle-output -nogpulib -nogpuinc -O3 -std=c++17
HSA_LINK := -L$(ROCR)/opt/rocm/lib -Wl,-rpath-link,$(ROCR)/usr/lib -lhsa-runtime64 -Wl,--disable-new-dtags,-rpath,$(ROCR)/opt/rocm/lib:$(ROCR)/usr/lib

$(BUILD)/hip/%.hsaco: hip/%.hip hip/hipmini.h
	@mkdir -p $(BUILD)/hip
	$(HIPCC) -o $@ $<

$(BUILD)/hsa_rt.o: $(SRC)/hsa_rt.cpp $(SRC)/hsa_rt.hpp
	$(CXX) $(CXXFLAGS) -I$(ROCR)/opt/rocm/include -c $< -o $@

$(BUILD)/bench_gemm: hip/bench_gemm.cpp $(BUILD)/hsa_rt.o $(BUILD)/hip/gemm.hsaco
	$(CXX) $(CXXFLAGS) hip/bench_gemm.cpp $(BUILD)/hsa_rt.o -o $@ $(HSA_LINK)

hip: $(BUILD)/bench_gemm
.PHONY: hip

$(BUILD)/shi4_fit.o: $(SRC)/shi4_fit.cpp $(SRC)/shi4_fit.hpp $(SRC)/hsa_rt.hpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/test_fit: hip/test_fit.cpp $(BUILD)/shi4_fit.o $(BUILD)/hsa_rt.o $(BUILD)/hip/fit.hsaco
	$(CXX) $(CXXFLAGS) hip/test_fit.cpp $(BUILD)/shi4_fit.o $(BUILD)/hsa_rt.o -o $@ $(HSA_LINK)

hip: $(BUILD)/test_fit

$(BUILD)/make_shi4: tools/make_shi4.cpp $(BUILD)/shi4_fit.o $(BUILD)/vk_fit.o $(BUILD)/vk.o $(BUILD)/hsa_rt.o $(BUILD)/hip/fit.hsaco $(BUILD)/spv/.stamp
	$(CXX) $(CXXFLAGS) -Ithird_party -I$(ROCR)/opt/rocm/include tools/make_shi4.cpp $(BUILD)/shi4_fit.o $(BUILD)/vk_fit.o $(BUILD)/vk.o $(BUILD)/hsa_rt.o -o $@ -lvulkan $(HSA_LINK)

hip: $(BUILD)/make_shi4

$(BUILD)/test_a4: hip/test_a4.cpp $(BUILD)/hsa_rt.o $(BUILD)/hip/a4.hsaco $(BUILD)/hip/gemm.hsaco
	$(CXX) $(CXXFLAGS) hip/test_a4.cpp $(BUILD)/hsa_rt.o -o $@ $(HSA_LINK)

hip: $(BUILD)/test_a4

$(BUILD)/bench_moe: hip/bench_moe.cpp $(BUILD)/hsa_rt.o $(BUILD)/hip/a4.hsaco $(BUILD)/hip/gemm.hsaco
	$(CXX) $(CXXFLAGS) hip/bench_moe.cpp $(BUILD)/hsa_rt.o -o $@ $(HSA_LINK)

hip: $(BUILD)/bench_moe
