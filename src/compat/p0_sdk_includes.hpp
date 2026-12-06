#pragma once

// The SDK 0.1.0 npu_cmd.hpp uses UCHAR_MAX without including <climits>.
// Supply it before every extension translation unit's includes on GCC 16.
#include <climits>
