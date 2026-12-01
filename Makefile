CXX ?= c++
CXXFLAGS ?= -O2 -g -std=c++20 -Wall -Wextra -Wshadow -Wno-missing-field-initializers
BUILD := build
SRC := src
OBJS := $(BUILD)/vk.o $(BUILD)/checkpoint.o $(BUILD)/model.o $(BUILD)/prefill.o $(BUILD)/sampler.o $(BUILD)/serve.o $(BUILD)/main.o
SHADERS := $(wildcard $(SRC)/shaders/*.comp) $(SRC)/shaders/common.glsl

all: $(BUILD)/engine $(BUILD)/spv/.stamp

$(BUILD)/%.o: $(SRC)/%.cpp $(wildcard $(SRC)/*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -Ithird_party -c $< -o $@

$(BUILD)/engine: $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@ -lvulkan

$(BUILD)/spv/.stamp: $(SHADERS)
	sh $(SRC)/shaders/build.sh $(BUILD)/spv
	@touch $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
