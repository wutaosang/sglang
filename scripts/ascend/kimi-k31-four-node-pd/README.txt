历史四机 PD 启动配置，整理日期 2026-11-23

拓扑
212 P node-rank0，209 P node-rank1。
216 D node-rank0，217 D node-rank1。
P 和 D 各自跨两机，是两个分布式实例。若“2P2D”指四个独立实例，这份记录不对应该拓扑。

完整93层 Kimi K3.1 w4a8。每个实例 TP8/EP8/PP4，分层24,23,23,23，NNODES=2。
PCP ON为P CP8/D CP1。OFF为P CP1/D CP1。
chunk16384，KV262400，静态内存比例0.97，最大运行请求8，缓存和图关闭。
DeepEP auto。P HCCL2048MiB、LL容量0。D HCCL256MiB、LL容量16。
HCCL_HOST_SOCKET_PORT_RANGE=auto，Ascend SDMA，MF store212:24746。
历史镜像qyb-1117为fb6fece6ff9246e3ab9d111889c108c0503b8b7b43139eff4ded02160c2e1abf。

使用
把本目录的4个sh文件放在四台机器相同位置，例如/home/w00948925/k31_four_node_pd_startup。
依次在各台宿主机执行以下命令，节点间可以立即启动，无需等待上一台就绪。
212: bash /home/w00948925/k31_four_node_pd_startup/launch_node.sh 212 on
209: bash /home/w00948925/k31_four_node_pd_startup/launch_node.sh 209 on
216: bash /home/w00948925/k31_four_node_pd_startup/launch_node.sh 216 on
217: bash /home/w00948925/k31_four_node_pd_startup/launch_node.sh 217 on
最后在212执行 bash /home/w00948925/k31_four_node_pd_startup/launch_router.sh
关闭本轮进程后，可将四条节点命令中的on改成off，进行PCP OFF启动。

默认K31_TASK=/home/w00948925/k31_pd_scheduled_20261120_0600。
源码$K31_TASK/sglang/python，模型$K31_TASK/model93。
启动前检查模型config层数93以及四机源码一致，并确认设备和对应端口空闲。
服务日志$K31_TASK/manual_four_node/on或off，Router日志$K31_TASK/manual_four_node/router.log。
P HTTP30520/bootstrap9058，D HTTP30521，Router HTTP6718/metrics26718。
P rendezvous212:23260，D rendezvous216:23261。
start.sh和route.sh下载自历史任务目录，启动包装脚本仅整理显式环境参数。

验证范围
2026-11-20 10:10通过完整93层128输入/8输出、16384输入/8输出请求。
historical_probe_responses.json和historical_PROBE_PASS保留了成功证据。
当时属于源码同步9ff44033之前的运行快照，此后任务目录源码被同步过。
这些脚本本轮只做bash语法检查，未启动模型，也未将当前源码/容器组合重新认定为跑通。
历史CLI包含--disable-cuda-graph，新版SGLang可能需要更新图配置参数。
