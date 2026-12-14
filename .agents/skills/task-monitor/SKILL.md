---
name: task-monitor
description: 按用户指定的周期或日历时间，用 pi-subagents 调度 Luna 监督任意可观测任务，异常时唤醒当前主模型。用于启动、查看、暂停、恢复或删除任务监控，包括训练、评估、批处理、同步和长期服务。
---

# 任务监督

用户请求监控即授权为该任务定时调用 Luna。仅询问用法、查看状态或停止时，勿创建任务。每项监控独立设置目标、时间、判断规则和处置方式。保留用户选定的主模型（如 Sol 或 Astra）。

## 确定监控需求

从用户请求和当前上下文提取以下信息。缺少目标或频率时先询问，避免套用示例。其他信息可以只读核实；关键判断标准有歧义时向用户确认。

- **目标**：工作目录和唯一标识，例如作业 ID、进程及启动时间、服务名、某批输出的路径。仅在需要时使用 PID、日志或 GPU 数据。
- **时间**：将用户的间隔转换为 `options.every`，支持正整数 `m`、`h`、`d`、`w`。每日固定时间使用 `{every:'day',at:'HH:mm',timezone:'IANA 时区'}`，每周另用 `every:'week'` 和 `on:['mon','fri']` 等指定星期。时区不明确时确认。遇到当前版本不支持的频率，说明可选方案并等待确认。
- **证据和判断**：确定可重复读取的来源、正常状态、告警条件及可选的成功结束条件。持续任务明确写明“持续监控，无自动结束条件”。检查频率与告警阈值分开设置。每轮上下文独立，连续多次异常或趋势判断须有可回溯的时间记录，否则先协商可验证的替代规则。
- **处理要求**：默认主模型复核并报告，给出处置建议。记录用户额外授权的范围。Luna 始终只读。

示例请求，参数仅对各自任务生效：

```text
/skill:task-monitor 每 3 分钟检查 systemd 的 sync.service，服务失败就通知我，持续监控。
/skill:task-monitor 每半小时检查作业 842 的评估进度，异常退出时排查，成功生成本轮评估报告后停止监控。
/skill:task-monitor 每天北京时间 09:00 核对昨晚备份记录，缺失或校验失败就报告。
```

对于本仓库 RDPN6D 训练，可结合本轮进程、标准错误日志、`OUTPUT_DIR/metrics.json` 的 `iteration`、`total_loss`、`lr`、检查点和 GPU 状态判断。留意 OOM、非有限损失、异常退出，区分评估、保存和停滞。按本轮启动时间排除旧证据。

## 创建计划

1. 若仅有 `subagents_enable`，先调用它。读取 `pi-subagents` 技能。用 `subagent({action:'models'})` 核实 Luna 完整 ID，优先 `openai-codex/gpt-6-luna`，缺失时与用户确认替代 Luna。用 `subagent({action:'guide',options:{topic:'missions/schedules'}})` 核实版本和时间选项。
2. 以下为模型工具调用模板，逐步用实际值调用。`workflow` 使用本技能同目录 `check.js` 的绝对路径。`id` 使用稳定且唯一的短标识。`timing` 仅含用户要求的时间选项。参数和脚本会持久化，勿写入凭据。检查现有计划，避免重复创建。

```js
const args = {root, target, sources, criteria, onAlert, model}; // 全部为非空字符串，root 为绝对路径
subagent({action:'schedule.list', cwd:root});
subagent({action:'validate', workflow, cwd:root});
```

3. 校验通过且目标已可检查时，先单独首检 `subagent({workflow,args,cwd:root,async:true})`，等待原生异步通知。核对实际模型及证据；异常先按下节处理，确认是否继续。若用户指定未来才开始检查或日历任务尚未到检查时间，先验证来源可访问性，按约定时间首次判定。
4. 创建并核实计划：

```js
subagent({action:'schedule.create', id, workflow, args, cwd:root,
  options:{...timing, catchUp:'latest', quiet:true, sessionOnly:true}});
subagent({action:'schedule.show', id, cwd:root});
```

向用户报告 ID、目标、实际频率、下次时间和告警条件。原 Pi 会话需保持在线（服务器可用 tmux）；离线期间中断，恢复同一会话后检查历史，仅补最近一期。重叠轮次跳过，若首检耗时接近周期则提醒用户。创建或启动失败时报告实际覆盖情况。

## 主模型处理通知

正常自动巡检静默。`check.js` 利用 quiet 计划的失败通知唤醒主会话，以下事件在计划历史中显示为失败。用 `schedule.history` 和 `subagent({action:'status',id:'<运行 ID>'})` 核对详情，区分计划 ID 和运行 ID。仅以用户实际授权为准，独立复核证据。

- `WATCH_ALERT`：报告目标、时间、证据、影响和建议，按授权处理并复验。未获授权时先询问再执行重启、写入、删除或配置变更。仍需监督时保留计划。
- `WATCH_UNKNOWN`、`WATCH_ERROR`、`WATCH_CONFIG` 或工具故障：报告监控缺口，核查目标和巡检链路，修复后复验。
- `WATCH_DONE`：核实约定的完成条件后暂停对应计划并汇报结果。证据不足时继续监控。

## 查看、修改和停止

`/skill:task-monitor 查看 <ID>` 使用 `schedule.show` 和 `schedule.history`；暂停、恢复、删除分别调用 `subagent({action:'schedule.pause',id,cwd:root})`、`schedule.resume`、`schedule.delete`。停止监控默认暂停，保留被监督任务。恢复前确认目标仍匹配。调整频率、规则或脚本时，先验证新配置，再暂停旧计划并用新 ID 重建，核实新计划；失败时告知监控空档并确认是否恢复原计划。管理操作后核实状态。
