// ds41_cpu.cpp: V4.1's experts on the CPU: not yet
#include "ds4_cpu.hpp"
#include "ds4_cpub.hpp"
namespace ds4 {
void take_x(const uint32_t*, uint32_t, float, float*) {}
CpuExperts::CpuExperts(int) {}
CpuExperts::~CpuExperts() {}
bool CpuExperts::supported() { return false; }
void CpuExperts::start(const CpuExpert*, int, int, float*) {}
void CpuExperts::wait() {}
CpuBatch::CpuBatch(int) {}
CpuBatch::~CpuBatch() {}
bool CpuBatch::supported() { return false; }
long CpuBatch::submit(BatchJob&&) { return -1; }
bool CpuBatch::done(long) const { return true; }
void CpuBatch::wait(long) const {}
}  // namespace ds4
