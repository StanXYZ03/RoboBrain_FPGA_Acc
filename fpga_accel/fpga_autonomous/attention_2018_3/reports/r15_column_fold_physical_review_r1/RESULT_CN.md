# R15本机有界物理终态

终态：bounded_failure_preserved。原始完整综合DCP、控制脚本、五类RTL门、所有原生阶段退出与关闭检查点CRC/SHA均核对。阶段记录为{"opt": {"returncode": 0, "elapsed_s": 383.516, "stop_reason": null}, "place": {"returncode": 0, "elapsed_s": 3716.531, "stop_reason": null}, "place_reports": {"returncode": 0, "elapsed_s": 558.047, "stop_reason": null}, "route": {"returncode": 98, "elapsed_s": 5400.687, "stop_reason": "timeout"}}。

真实报告（没有取得的阶段不填零）：{"place_reports": {"resources": {"LUT": 168420, "FF": 132195, "BRAM36_equivalent": 633, "DSP": 1190, "CLB": 29685}, "timing": {"max_slack_ns": -2.716, "min_slack_ns": -0.141}, "DRC_violations": 290}}。完整最差路径、路由状态原文/数字、DRC和严重警告保留在JSON与原始报告；原生退出0不自动代表时序或DRC通过。

沿用5ns及显式BUFGCE_X0Y0 OOC源。NoBramPowerOpt、RuntimeOptimized place/route是预先声明的有界流程，后两者减少迭代，未使用忽略时序的Quick；指令语义核对[AMD UG904 v2018.3](https://docs.amd.com/api/khub/documents/1L9RR_SaSyaOlegqnaskpw/content#page=70)。它与父版Default物理流程不同，不能把差值孤立归因于列复用。外部IO delay、真实PS/DDR/板卡时钟/模型/能耗均未资格。

有界回收只作用于本次自有Job中逐句柄核对的成员，每阶段最多三轮；512MiB/2GiB持续10秒与预设限时保持。所有失败与部分文件均保留。若主机保护或限时终止，不能由此宣称器件不能容纳该电路。本轮按既定收尾范围交付，不自动扩大新电路或重试。
