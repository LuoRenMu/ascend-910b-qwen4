"""Build generalized AscendC GroupedMatmulSwigluQuantV2 (flow_v2):
- M == 32 (C=1): full AIC/AIV overlap (PlanRows214 + ComputeRows214 + Prepare214/Complete214)
- ALL M > 0 (C=1..C=128, loopCount==1): generalized 8-way skip in mid.h, O(log 256) binary search in post.h, instant end-index in pipeline.h!
"""
from pathlib import Path
import sys, hashlib

p = Path(sys.argv[1])  # .../src/grouped_matmul_swiglu_quant_v2/op_kernel

def openh(name):
    return p / f'grouped_matmul_swiglu_quant_v2_a8w4_msd_{name}.h'

def edit(name, edits):
    src = openh(name)
    old = src.read_text()
    lines = old.splitlines(True)
    for begin, end, value in sorted(edits, reverse=True):
        lines[begin - 1:end] = [value + '\n']
    src.write_text(''.join(lines))
    print(f"Patched {name}.h (orig sha256={hashlib.sha256(old.encode()).hexdigest()[:12]})", flush=True)

def one(s, k, r):
    assert s.count(k) == 1, f"Expected 1 occurrence of: {k[:80]}"
    return s.replace(k, r)

# Save original post.h lines before editing for overlap_patch
orig_post_lines = openh('post').read_text().splitlines(True)

# 1. Generalized predicate: ALL M > 0 (not just M == 32!)
pred_all = '''workspaceSplitConfig.loopCount == 1 && workspaceSplitConfig.M > 0 &&
            gmmSwigluQuantV2BaseParams->groupListType == 0 &&
            gmmSwigluQuantV2BaseParams->K == 2048 && gmmSwigluQuantV2BaseParams->N == 1024'''

edit('pipeline', [(174, 173, '''    // OPT-V5: generalized TP1 W4A8 single-workspace span covers all 256 experts for ALL M > 0.
    if (''' + pred_all + ''' && gmmSwigluQuantV2->groupListLen == 256) {
        workspaceSplitConfig.rightMatrixExpertEndIndex = 255;
        workspaceSplitConfig.isLastLoop = true;
        return;
    }''')])

edit('mid', [(184, 183, '''        // OPT-V5: generalized 8-way empty-expert skip + lazy SetOrgShape for ALL M > 0.
        if (''' + pred_all + ''' && workspaceSplitConfig.rightMatrixExpertEndIndex == 255) {
            uint32_t ticket = coreIdx;
            uint32_t from = 0;
            const uint32_t totalM = static_cast<uint32_t>(workspaceSplitConfig.M);
            for (uint32_t expert = 0; expert < 256 && from < totalM; ++expert) {
                if ((expert & 7U) == 0 && groupListGM.GetValue(expert + 7) == from) {
                    expert += 7;
                    continue;
                }
                uint32_t upto = static_cast<uint32_t>(groupListGM.GetValue(expert));
                if (upto == from) {
                    continue;
                }
                uint32_t rows = (upto - from) * 2;
                uint32_t blocks = Ceil(rows, mnConfig.singleM);
                uint32_t tiles = blocks * mnConfig.blockDimN;
                if (ticket < tiles) {
                    mnConfig.m = rows;
                    mnConfig.blockDimM = blocks;
                    mnConfig.xBaseOffset = from * 2U * 2048U;
                    mnConfig.yBaseOffset = from * 2U * 1024U;
                    mm.SetOrgShape(mnConfig.m, mnConfig.n, mnConfig.k);
                    do {
                        mnConfig.mIdx = ticket / mnConfig.blockDimN;
                        mnConfig.nIdx = ticket % mnConfig.blockDimN;
                        MMCompute(expert, mnConfig, workspaceSplitConfig);
                        ticket += gmmSwigluQuantV2BaseParams->coreNum;
                    } while (ticket < tiles);
                }
                ticket -= tiles;
                from = upto;
            }
            return;
        }''')])

post_lines_no_nl = [l.rstrip('\r\n') for l in orig_post_lines]
assert 'int64_t curStartIdx' in post_lines_no_nl[277] and 'curStartIdx -=' in post_lines_no_nl[300]
edit('post', [(278, 302, '''    // OPT-V5: O(log 256) binary search over cumulative groupListGM for ALL M > 0.
    if (''' + pred_all + ''' && gmmSwigluQuantV2->groupListLen == 256 &&
            vecConfig.startIdx < workspaceSplitConfig.M) {
        uint32_t lo = 0, hi = 255;
        #pragma unroll
        for (uint32_t turn = 0; turn < 8; ++turn) {
            uint32_t mid = (lo + hi) >> 1;
            if (groupListGM.GetValue(mid) <= vecConfig.startIdx) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        vecConfig.curGroupIdx = lo;
        vecConfig.nextUpdateInterVal = groupListGM.GetValue(lo) - vecConfig.startIdx;
    } else {
''' + '\n'.join('    ' + l for l in post_lines_no_nl[277:302]) + '''
    }''')])

# 2. Also keep the proven M==32 AIC/AIV overlap path (PlanRows214 / ComputeRows214 / Prepare214 / Complete214)
mid_src = openh('mid').read_text()
plan = '''
    __aicore__ inline void PlanRows214() {
        if ASCEND_IS_AIC {
            rowCount214 = 0;
            uint32_t width = Ceil(1024U, (uint32_t)gmmSwigluQuantV2BaseParams->baseN);
            uint32_t height = gmmSwigluQuantV2BaseParams->baseM;
            for (uint32_t t = coreIdx; t < 32 * width; t += gmmSwigluQuantV2BaseParams->coreNum) {
                uint32_t v = t / width;
                uint32_t row = ((v & 7U) << 2) | (v >> 3);
                uint32_t lo=0, hi=255, first=0, last=32;
                #pragma unroll
                for (int k=0; k<8; ++k) {
                    uint32_t point=(lo+hi)>>1;
                    uint32_t count=static_cast<uint32_t>(groupListGM.GetValue(point));
                    if (count<=row) {lo=point+1; first=count;}
                    else {hi=point; last=count;}
                }
                uint32_t delta=(row-first)*2;
                if (delta%height==0) {
                    rowPlan214[rowCount214++]=lo | (first<<8) | ((last-first)<<13)
                        | ((delta/height)<<19) | ((t%width)<<24);
                }
            }
        }
    }
    __aicore__ inline void ComputeRows214(WorkSpaceSplitConfig &ws) {
        if ASCEND_IS_AIC {
            xGM=xGM1; mmOutGM=mmOutGM1;
            MNConfig cfg;
            cfg.baseM=cfg.singleM=gmmSwigluQuantV2BaseParams->baseM;
            cfg.baseN=cfg.singleN=gmmSwigluQuantV2BaseParams->baseN;
            cfg.n=1024; cfg.k=2048;
            cfg.blockDimN=Ceil(cfg.n,cfg.singleN);
            for (uint32_t j=0; j<rowCount214; ++j) {
                uint32_t desc=rowPlan214[j];
                uint32_t start=(desc>>8)&31;
                cfg.m=((desc>>13)&63)*2;
                cfg.mIdx=(desc>>19)&31;
                cfg.nIdx=(desc>>24)&7;
                cfg.xBaseOffset=start*4096U;
                cfg.yBaseOffset=start*2048U;
                cfg.blockDimM=Ceil(cfg.m,cfg.singleM);
                mm.SetOrgShape(cfg.m,cfg.n,cfg.k);
                MMCompute(desc&255, cfg, ws);
            }
        }
    }
    uint32_t rowPlan214[32];
    uint32_t rowCount214 = 0;
'''
pos = mid_src.index('private:', mid_src.index('class GMMA8W4MidProcess'))
openh('mid').write_text(mid_src[:pos] + plan + mid_src[pos:])

def orig_slice(a, b):
    return ''.join(orig_post_lines[a - 1:b])

begin = orig_slice(379, 392)
end = orig_slice(393, 421)
for t, typ in [('weightAuxiliaryMatrixLocal', 'float'), ('mmLocal', 'half'), ('quantScaleLocal', 'float'), ('quantLocal', 'int8_t')]:
    end = one(end, '            ' + t + ' = ', '            LocalTensor<' + typ + '> ' + t + ' = ')
extra = '''
    VecConfig staged214;
    __aicore__ inline void Prepare214(WorkSpaceSplitConfig &workspaceSplitConfig, TPipe *pipe) {
        if ASCEND_IS_AIV {
            if (blockIdx >= 32) { return; }
            VecConfig &vecConfig = staged214;
            int64_t workspaceSplitLoopIdx = 0;
''' + begin + '''        }
        }
    }
    __aicore__ inline void Complete214(WorkSpaceSplitConfig &workspaceSplitConfig) {
        if ASCEND_IS_AIV {
            if (blockIdx >= 32 || blockIdx >= staged214.usedCoreNum) { return; }
            VecConfig &vecConfig = staged214;
''' + end + '''        }
    }
'''
post_src = openh('post').read_text()
openh('post').write_text(one(post_src, '    static constexpr float FLOAT_INF', extra + '    static constexpr float FLOAT_INF'))

pipe_src = openh('pipeline').read_text()
branch = '''
    // Single-workspace M==32 AIC/AIV overlap fast path.
    if (workspaceSplitConfig.loopCount == 1 && workspaceSplitConfig.M == 32 &&
            gmmSwigluQuantV2BaseParams->groupListType == 0 && gmmSwigluQuantV2->groupListLen == 256 &&
            gmmSwigluQuantV2BaseParams->K == 2048 && gmmSwigluQuantV2BaseParams->N == 1024 &&
            gmmSwigluQuantV2BaseParams->coreNum >= 8 && gmmSwigluQuantV2BaseParams->baseN >= 128 &&
            gmmSwigluQuantV2BaseParams->baseM >= 2 && (gmmSwigluQuantV2BaseParams->baseM & 1) == 0) {
        UpdateWorkSpaceSplitConfig(workspaceSplitConfig, 0);
        midProcess.PlanRows214();
        preProcess.Process(workspaceSplitConfig, 0, pipe);
        if ASCEND_IS_AIV { pipe->Reset(); }
        SyncAll<false>();
        midProcess.ComputeRows214(workspaceSplitConfig);
        postProcess.Prepare214(workspaceSplitConfig, pipe);
        SyncAll<false>();
        postProcess.Complete214(workspaceSplitConfig);
        if ASCEND_IS_AIV { pipe->Destroy(); }
        return;
    }
'''
openh('pipeline').write_text(one(pipe_src, '    preProcess.Process(workspaceSplitConfig, 0, pipe);', branch + '    preProcess.Process(workspaceSplitConfig, 0, pipe);'))
print("ALL flow_v2 AscendC headers patched successfully!", flush=True)
