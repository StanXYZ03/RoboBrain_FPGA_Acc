# Run from the repository root. Optional targets need Vitis HLS or llama.cpp headers.
OUT ?= build/prototype_tests
HLS_INCLUDE ?= $(XILINX_HLS)/include
GMP ?= -lgmp
KV := fpga_accel/kv_handoff
SP := fpga_accel/sparse_q8_research
NX := fpga_accel/system_redesign
FLAGS := -std=c++17 -O2 -ffp-contract=off

.PHONY: check unpack greedy
check: $(OUT)/bulk_plan $(OUT)/strided_plan $(OUT)/probability
	$(OUT)/bulk_plan
	$(OUT)/strided_plan
	$(OUT)/probability

$(OUT):
	mkdir -p "$@"

$(OUT)/%_plan: $(KV)/test_%_plan.cpp $(KV)/bulk_plan.h | $(OUT)
	$(CXX) $(FLAGS) $< -o $@

$(OUT)/probability: $(NX)/probability_state_cost.cpp $(NX)/probability_state_cost_tb.cpp | $(OUT)
	$(CXX) $(FLAGS) $^ -o $@

greedy: | $(OUT)
	$(CXX) $(FLAGS) -I"$(LLAMA_SRC)/include" -I"$(LLAMA_SRC)/ggml/include" $(KV)/test_resume_greedy.cpp -o $(OUT)/greedy
	$(OUT)/greedy

unpack: $(OUT)/native $(OUT)/stream
	@set -e; run=$$(mktemp -d "$(OUT)/unpack.XXXXXX"); \
	  echo "Results: $$run"; \
	  $(OUT)/native "$$run/native.csv"; \
	  $(OUT)/stream "$$run/stream.csv"; \
	  cmp "$$run/native.csv" "$$run/stream.csv"

$(OUT)/%: $(SP)/%.cpp $(SP)/test_unpack_bytes.cpp $(SP)/sparse_gemv_matrix.h $(SP)/sparse_gemv_tile.cpp $(SP)/sparse_gemv_tile.h | $(OUT)
	$(CXX) $(FLAGS) -I"$(HLS_INCLUDE)" -DUNPACK_SOURCE='"$*.cpp"' $(SP)/test_unpack_bytes.cpp $(GMP) -o $@
