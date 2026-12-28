import argparse
import json
from pathlib import Path


POLICY_LABELS = {'forced_mmq': '原型固定 MMQ', 'stock': 'NX 默认调度'}


def shape(arm):
    projections = arm['trace']['projection_launches']
    if len(projections) != 3:
        return '无完整 MMQ 记录', '—', '—'
    j = '/'.join(str(p['J']) for p in projections)
    blocks = '/'.join(str(p['ctas']) for p in projections)
    fixes = sum(p['ctas'] for p in arm['trace']['split_k_fixes'])
    return j, blocks, str(fixes)


def report(result):
    forced = result['policies']['forced_mmq']['cases']
    crossing = []
    before_crossing = []
    for case in forced:
        by_visual = {arm['nx_visual_rows']: arm for arm in case['arms']}
        baseline_rows = case['baseline_visual_rows']
        baseline_j = shape(by_visual[baseline_rows])[0]
        for moved in range(1, baseline_rows + 1):
            arm = by_visual[baseline_rows - moved]
            if shape(arm)[0] != baseline_j:
                crossing.append((moved, arm['paired_nx_saving_ms']['median']))
                break
            before_crossing.append(arm['paired_nx_saving_ms']['median'])
    lines = [
        '# 第 15 层视觉行分流实测', '',
        '## 结论', '',
        '在共同精算行逐位一致的固定 MMQ 路径中，五份真实激活的所有视觉行切分均保持主投影 '
        '76/76/6 个 CUDA 线程块及额外归并 24 个线程块。Token 方向每个投影均只有一个逻辑块。', '',
        f'文字 37–40 行时，至少移出 {min(moved for moved, _ in crossing)} 个回填视觉行，J 才由 48 降为 40。'
        f'在首个出现块宽变化的切分点，NX 的配对耗时中位节省 '
        f'{min(ms for _, ms in crossing):.3f}–{max(ms for _, ms in crossing):.3f} ms。'
        f'其余未变窄的切分点，中位节省最高 {max(before_crossing):.3f} ms。', '',
        '## 测量范围', '',
        '用五份已封存的真实 NX 激活重放第 15 层 FFN。每例有 32 个视觉 Token 和 36–40 行文字。'
        '基线由 NX 精算全部文字行和原回填规则选中的 4–11 个视觉行，其他视觉行继续走原仿射路径。'
        '实验逐行减少 NX 精算的视觉行，直到只精算文字行。两个 CUDA 调度分别交错执行。', '',
        '每臂 1 次跟踪与数值校验、5 次预热、19 次正式计时。计时覆盖动态索引上传、RMSNorm、'
        '选择及写回、三个投影、SwiGLU 和仿射。固定 MMQ 路径包含 Q8 激活量化。CUDA 矩阵读取常驻权重的开销在算子计时内。'
        'NX 单次 GGUF 读入及上传另存于原始 `METADATA.json`。', '',
    ]
    for policy, data in result['policies'].items():
        lines += [f'## {POLICY_LABELS[policy]}', '',
                  '| 文字行 | 移出全部回填行 | J 基线→只算文字，gate/up/down | 主 CTA 基线→只算文字 | 额外归并 CTA 基线→只算文字 | NX 中位耗时，ms | 配对节省中位，ms |',
                  '|---:|---:|---|---|---|---:|---:|']
        count = 0
        bit_exact = 0
        readable = 0
        reductions = 0
        max_error = 0.0
        for case in data['cases']:
            by_visual = {arm['nx_visual_rows']: arm for arm in case['arms']}
            base = by_visual[case['baseline_visual_rows']]
            text = by_visual[0]
            a, b = shape(base), shape(text)
            t0, t1 = base['timing_ms']['median'], text['timing_ms']['median']
            paired = text['paired_nx_saving_ms']['median']
            lines.append(f'| {case["text_rows"]} | {case["baseline_visual_rows"]} | {a[0]} → {b[0]} | '
                         f'{a[1]} → {b[1]} | {a[2]} → {b[2]} | {t0:.3f} → {t1:.3f} | {paired:+.3f} |')
            reductions += case['minimum_moved_rows_for_main_cta_drop'] is not None
            readable += all(by_visual[visual]['trace']['main_ctas'] is not None for visual in range(case['baseline_visual_rows'] + 1))
            for visual in range(case['baseline_visual_rows']):
                count += 1
                bit_exact += by_visual[visual]['numeric']['bit_exact_vs_refill']
                max_error = max(max_error, by_visual[visual]['numeric']['relative_l2_vs_refill'])
        lines += ['', f'{data["counters"]["operator_graphs_completed"]} 次图执行。{count} 个分流对照中，'
                   f'共同精算行有 {bit_exact} 组逐位一致。']
        if readable:
            lines += [f'完整解析 {readable} 份激活的 MMQ 主 CTA，其中 {reductions} 份出现 CTA 减少。', '']
        else:
            lines += [f'最大相对 L2 差为 {100 * max_error:.3f}%。默认路径可见三次 Q8 权重到 FP16 的反量化。'
                      '本次 CUDA runtime 跟踪无法直接观察矩阵库内部网格。随后尝试的 CUPTI 驱动跟踪在启动时遇到 '
                      '`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`，补测未发射计算图。', '']
    lines += [
        'MMQ 的 J 是 Token 方向的分块宽度。按运行库 `mmq.cuh` 的映射，逻辑 Token 块数为 '
        '`ceil(精算行数 / J)`。启用 stream-K 时还需核对实际网格和额外归并核，因此报告同时保留三种计数。', '',
        '## 双板计时状态', '',
        '未运行 ZCU102 上同精度的三个 FFN 投影。此次现场检查未识别到 ZCU102 调试接口或可验证的计算端点。'
        'FPGA 权重读取、NX↔ZCU102 往返传输、返回数据验证与合并写回，以及两板完成后的总墙钟时间均未实测。'
        '表中只含 NX 当前可量到的分流效应，双板是否净加速仍待实测。整机推理延迟也未在本轮测量。', '',
        '## 复核入口', '',
        '- `RESULT.json` 包含所有移出行数、实际 CUDA 网格、每臂计时分布和共同行数值校验。',
        '- `nx_evidence/` 包含原始日志、编译与运行命令、实际模型和捕获文件的前后 SHA-256。',
        '- `BOARD_RECHECK.json` 记录 VPN 恢复后工作站、服务器和 NX 的连接核查。',
        '- `stock_driver_trace/TRACE_FAILURE.json` 保留默认矩阵库驱动跟踪的权限错误和执行计数。',
    ]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('result', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding='utf-8'))
    with args.report.open('x', encoding='utf-8') as output:
        output.write(report(result))


if __name__ == '__main__':
    main()
