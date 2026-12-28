# R6包类型约束系数采样：内部接口R2（实际局部路由已通过）

当前顶层src/native_mass_cache_r1.sv，1920bit系数bank控制src/native_u25_mass_state_r2.sv；不是NX Attention命令，source7/ABI1、4B Q8/第6视觉层后K32/评分保持。真实矩阵、共同点预扫、PV与末输出/全控制及IO尚未连接。

输入仍原120个W40/拍、8相位、188位完整header，真实N96 RAM/32读口/两包缓冲及有效组。SOURCE_RADIX_KIND=1只测raw→9位物理指数减3；Kind2不重复减3，但本组合尚未资格。header version187:180/final179、request178:147、epoch146:131、tile_id130:99、layer98:91、head90:83、qstart82:67、kstart66:51、qtotal50:35、ktotal34:19、rows18:15、keys14:8、radix7:0完整保留；bit147是request最低位。全局qstart不截成本地cache rowbase，后者为0。

context_data2889bit：第r行[r*256+:256]为32个P8，scale在[2560+r*32+:32]，本地rowbase2888:2880=0。另meta188、owner16、group2、gamma160、rowmask10、group_valid/gamma_valid以及mass250/valid/final，合计3519位held bundle在valid&&!ready保持。每N96片仍4个物理G32 context，无效组/行codes与scale零。mass每行25bit于[r*25+:25]，是该片所有有效组更新后的U25；mass_valid仅group0，final仅group0且kstart+keys==ktotal，其他group不可重复处理分母。gamma也仅group0一次。

分母原RNE(alpha*old/65535)+RNE(beta*localU21/65535)顺序不变，首次无history alpha必须0；local只接一次LA/p8_pop，不接可重复PW。U25上界23068320，单位65535；HLS raw2拍/II1，高字1且低字<=上界先验证再缩25bit，控制交付MR3拍。A7/A8原始检测时点不延后。P8/U16和两次FP32 Pscale舍入均保持。

R6唯一新私有提示coefficient_payload_present来自现成exp_output_valid&&exp_is_coefficient，只限制未seen bank采样，避免把共用exp_values上的分数包当系数负载。提示不代表owner或算术资格：原C完整identity/mask/组序/duplicate/firstalpha0/seen提交与正式握手保持。提示1坏owner可预采样但不能issue；提示0即使数据变化也不得写开放bank；seen1银行冻结，正确C覆盖全部有效行后下一拍才能issue。5文件仅产生/传递/使用一位组合提示，无新增正常流水级或payload容量；物理资源增加必须实测，不能称零成本。

原始分数槽释放后，完整cache188位及mass descriptor仍存到cache_done；私有9位引用={slot1,tile2,row4,group2}解析不可复用描述符。所有已发和缓存结果在owner local done前均推测；晚片失败04必须丢弃该owner全部结果（含已发4context），新begin、取消与复位须等/清所有在途标志。原本地tag16失败脉冲的上层仍需持完整owner映射；NX事务回滚尚未实现。

当前38成功18异常464context、1375主更新/100片550行/400context、75同拍转发，七故障/七次10行恢复、全宽9成功3拒绝144context、错P8实际零cache RAM写全部通过；原所有非活动事件、数值、周期和全局顺序同R5。新增类型0开放bank冻结、类型1坏owner不能issue等专测通过。主CSCORE_BLOCK计1612周期，全部1699周期/11825候选行对，非distinct包数。

同一观察器/刺激未改DUT，主1920bit银行已知变化R6 16131，严格同原R4；全部16183同原R4，未类型门R5主179191。各1920 X到已知单列，已知到X0。主coefficient load14870行对（正式1375/未接受13495），全15063（reset/abort5）。这些不是时钟树、CE、毛刺、门级或板能耗，不主张整机节能。

当前实际综合43138 LUT/31093FF/192BRAM36/6DSP，比R5合成+668LUT/+23FF，单EXP/16ROM对、0环路/锁存/黑盒。当前R6首次实际fresh placement/reset驱动复制/RuntimeOptimized/route于672.126秒关闭：62313网络全部布线、0路由错误，实际43279 LUT/31099FF/192BRAM36/6DSP。原5ns内部setup +.107ns、hold +.036ns均MET；13级最坏4.476ns/read_slot到原始BRAM WEBWE，79.088%为布线；保留RTSTAT-10无可布线负载警告。
条件旧账本W32/W40剩3300/1991 LUT，全部算子漏项仍欠，旧PV占位不可双算或当免费；这个局部真实合格结果不证明整体放得下、整核时钟、外部IO、模型净收益或主创新。R5实际42618LUT、+.049/+.041ns保持为更低面积对照，不能据R6更大setup余量推导全系统更快。
规范功能/周期/故障/活动入口native_mass_packet_type_review_r2/RESULT.json；实际综合native_mass_area_review_r1，实际物理native_mass_physical_review_r1/RESULT.json。R1待物理文字仅历史，不再作为最新资格。源kind1限定仍在。后续优先接真实V尺度存储/共同点预扫、矩阵供数、共享阵列仲裁、PV与最终输出，不继续盲目微调该块或扩大24层/Decode。
