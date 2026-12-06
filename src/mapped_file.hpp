// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include "core/mapped_file.hpp"

namespace ysknio {

using MappedFile = yskn::core::MappedFile;

inline bool release_file_pages(const void* p, size_t n) noexcept {
  return yskn::core::release_file_pages(p, n);
}

}  // namespace ysknio
