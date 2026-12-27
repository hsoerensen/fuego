// Stands in for PyTorch's header, for the checks in its attention.
#pragma once
#include <stdexcept>
#define TORCH_CHECK(c, ...) do { if (!(c)) throw std::runtime_error("attention: " #c); } while (0)
