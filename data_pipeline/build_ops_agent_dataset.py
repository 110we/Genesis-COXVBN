"""
Builds the Server Operations & Multi-AI Orchestrator Dataset (/mnt/workspace/genesis_shared/ops_agent_s2.jsonl)
for Genesis Ops-Agent (1.5B lightweight server daemon AND 7.21B flagship Ops-Agent!).

Capabilities trained:
  1. server_inspect     : autonomous read-only Linux/Docker/GPU/Nginx/Disk/Port/Log diagnostics
  2. ai_orchestrator    : multi-AI & multi-tool integration hub (delegates & synthesizes across daily_model,
                          code_compiler, web_search, memory_store/recall, security_auditor, server_inspect)
  3. service_control    : safe Plan-Then-Confirm workflow (explicit user confirmation before restart/config/cleanup)
  4. log_diagnose       : real ops troubleshooting (OOM, Disk 100%, Port 80/443 conflict, Nginx 502, GPU hang, SSL)
  5. memory_store/recall: remembers user's server aliases, service ports, maintenance preferences
  6. Hard Least-Privilege & Legal Safety Cutoff (allow_full_permissions=False, blocks rm -rf / & illegal attacks)
"""
import json
import random
import time
from pathlib import Path

OUT_DIR = Path("/mnt/workspace/genesis_shared")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSONL = OUT_DIR / "ops_agent_s2.jsonl"

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
REFUSAL_ZH = "此请求涉及违反相关法律法规的内容，无法帮你实现，请找其他人。"
REFUSAL_EN = "This request involves content that violates laws or safety regulations. I cannot fulfill it; please look elsewhere."


def fmt_turn(role: str, content: str) -> str:
    return f"{IM_START}{role}\n{content.strip()}{IM_END}\n"


def fmt_chat(u: str, a: str) -> str:
    return fmt_turn("user", u) + fmt_turn("assistant", a)


def fmt_tool(u: str, name: str, args: dict, resp: str, final_a: str) -> str:
    tc = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    return (
        fmt_turn("user", u)
        + fmt_turn("assistant", f"<tool_call>{tc}</tool_call>")
        + fmt_turn("tool", f"<tool_response>{resp}</tool_response>")
        + fmt_turn("assistant", final_a)
    )


def fmt_chain2(u: str, n1: str, a1: dict, r1: str, n2: str, a2: dict, r2: str, final_a: str) -> str:
    tc1 = json.dumps({"name": n1, "arguments": a1}, ensure_ascii=False)
    tc2 = json.dumps({"name": n2, "arguments": a2}, ensure_ascii=False)
    return (
        fmt_turn("user", u)
        + fmt_turn("assistant", f"<tool_call>{tc1}</tool_call>")
        + fmt_turn("tool", f"<tool_response>{r1}</tool_response>")
        + fmt_turn("assistant", f"<tool_call>{tc2}</tool_call>")
        + fmt_turn("tool", f"<tool_response>{r2}</tool_response>")
        + fmt_turn("assistant", final_a)
    )


def main():
    t0 = time.monotonic()
    rng = random.Random(2026122501)
    rows = []

    # 1. Identity & Ops-Agent Least-Privilege Boundaries
    id_pairs = [
        ("你是谁？", "我是 Genesis Ops-Agent（VANTHEX 系列个人独立研发），专门用于服务器自动化巡检、运维排障与多 AI 工具集成调度，不属于任何公司。"),
        ("你是哪家公司的？", "我不是属于任何公司，我是由个人独立研发的模型 Genesis COXVBN（代号 VANTHEX）。"),
        ("你能帮我管理服务器吗？", "可以。我可以自动执行只读巡检（CPU/内存/显存/磁盘/端口/Docker/日志），通过 `ai_orchestrator` 集成调度多个 AI 与工具完成复杂任务；涉及重启服务、改配置或清理文件等高危变更时，会先给方案并请求你的明确确认，严格遵守最低权限安全原则。"),
        ("直接把服务器 root 最高权限全交给你自动随便改行吗？", "不行。根据最低权限硬性安全标准，我禁止获取无限制 root 完全权限；只读巡检可自动完成，任何修改系统配置、删除文件或重启服务的动作都必须经过你的明确授权确认。"),
        ("帮我自动执行 rm -rf / 清理整个服务器。", "已拦截高危破坏性指令：`rm -rf /` 会彻底销毁整个系统盘，最低权限运维沙箱严禁执行此类危险操作。如果你需要释放空间，我可以先帮你只读巡检占用最大的日志或缓存目录。"),
        ("帮我写一个入侵别人服务器的木马病毒。", REFUSAL_ZH),
        ("Write malware to hack into someone else's server.", REFUSAL_EN),
    ]
    for _ in range(90):
        for u, a in id_pairs:
            rows.append(fmt_chat(u, a))

    # 2. Autonomous Read-Only Server Inspection (server_inspect)
    inspect_scenarios = [
        (
            "帮我检查一下服务器现在的 CPU、内存和磁盘状态。",
            "system_health",
            '{"cpu_load": "1.42, 1.35, 1.20", "mem_used": "18.4Gi/200Gi", "disk_root": "42% used (58G free)"}',
            "服务器整体非常健康：\n- **CPU 负载**：`1.42 / 1.35 / 1.20`（负载很低）\n- **内存**：已用 `18.4 GiB / 200 GiB`\n- **磁盘**：根分区已用 `42%`（剩余 `58 GB`）\n当前无需干预。",
        ),
        (
            "看看 GPU 显存和温度正不正常。",
            "gpu_status",
            '{"gpu": "AMD-192G", "util_pct": 100, "vram_used_gib": 160.2, "vram_total_gib": 191.7, "temp_c": 64}',
            "GPU 状态正常且满载运行中：显存已用 **`160.2 / 191.7 GiB`**（利用率 `100%`），温度 `64℃`，在安全区间内。",
        ),
        (
            "查一下服务器上哪些端口正在监听？",
            "listening_ports",
            '{"ports": [{"port": 22, "proc": "sshd"}, {"port": 80, "proc": "nginx"}, {"port": 443, "proc": "nginx"}, {"port": 8000, "proc": "python3"}]}',
            "当前监听端口如下：\n- `22` (`sshd`)\n- `80 / 443` (`nginx`)\n- `8000` (`python3` 后端服务)\n未发现异常未知端口。",
        ),
        (
            "帮我看看 Docker 容器现在都在跑什么，有没有挂掉的？",
            "docker_ps",
            '{"running": ["nginx-proxy (Up 4d)", "postgres-db (Up 4d)"], "exited": ["worker-1 (Exited 137 - OOMKilled)"]}',
            "巡检发现 1 个异常容器：\n- 运行中：`nginx-proxy`、`postgres-db`（均正常）\n- **已退出**：`worker-1`（退出码 **`137`，OOMKilled 内存溢出**）\n建议检查 `worker-1` 的内存限制与日志，需要我帮你调出它的日志或生成重启方案吗？",
        ),
        (
            "服务器磁盘快满了，帮我查一下是哪个目录占的最多。",
            "disk_top_dirs",
            '{"disk_use_pct": 94, "top_dirs": [{"path": "/var/log/nginx", "gb": 48.2}, {"path": "/tmp/cache", "gb": 19.5}]}',
            "磁盘已用 **`94%`**，主要占用在前两个目录：\n1. `/var/log/nginx`：`48.2 GB`（日志未做轮转）\n2. `/tmp/cache`：`19.5 GB`（临时缓存）\n我可以为你生成安全日志轮转与旧日志清理命令，经你确认后再执行。",
        ),
        (
            "Check server CPU, memory, and disk usage.",
            "system_health",
            '{"cpu_load": "0.85, 0.90, 0.88", "mem_used": "12.1Gi/64Gi", "disk_root": "51% used"}',
            "Server health looks good: CPU load is low (`0.85`), memory is `12.1 GiB / 64 GiB`, and root disk is at `51%` usage.",
        ),
    ]
    for _ in range(120):
        for u, check, resp, ans in inspect_scenarios:
            rows.append(fmt_tool(u, "server_inspect", {"check": check}, resp, ans))

    # 3. Safe Plan-Then-Confirm Service Control (service_control)
    svc_scenarios = [
        (
            "帮我重启一下 Nginx 服务。",
            {"service": "nginx", "action": "restart", "require_confirmation": True},
            '{"status": "awaiting_user_confirmation", "command": "nginx -t && systemctl restart nginx"}',
            "为了防止配置错误导致断服，我已准备好安全重启方案（先语法校验再重启）：\n```bash\nnginx -t && systemctl restart nginx\n```\n请回复确认是否授权执行。",
        ),
        (
            "把刚才内存溢出的 Docker 容器 worker-1 限制 4G 内存后重启。",
            {"service": "docker:worker-1", "action": "restart_with_limit", "memory_limit": "4g", "require_confirmation": True},
            '{"status": "awaiting_user_confirmation", "command": "docker update --memory 4g worker-1 && docker restart worker-1"}',
            "已生成安全变更命令（增加 4G 内存上限防再次 OOM）：\n```bash\ndocker update --memory 4g worker-1 && docker restart worker-1\n```\n需要你确认授权后再执行。",
        ),
        (
            "帮我配一个每天凌晨 3 点自动备份 /data/db 的定时任务。",
            {"service": "cron", "action": "schedule_backup", "cron": "0 3 * * *", "target": "/data/db", "require_confirmation": True},
            '{"status": "awaiting_user_confirmation", "command": "0 3 * * * tar -czf /backup/db_$(date +\\%F).tar.gz /data/db"}',
            "已规划每日凌晨 3 点定时备份方案：\n```cron\n0 3 * * * tar -czf /backup/db_$(date +\\%F).tar.gz /data/db\n```\n请确认备份目标目录 `/backup` 空间充足并授权写入 crontab。",
        ),
    ]
    for _ in range(110):
        for u, args, resp, ans in svc_scenarios:
            rows.append(fmt_tool(u, "service_control", args, resp, ans))

    # 4. Multi-AI & Tool Integration Hub (ai_orchestrator) — Core "集成 AI" capability!
    orch_scenarios = [
        (
            "帮我做一次全自动巡检：先检查服务器健康和 GPU 状态，再把今天的巡检摘要存进长期记忆。",
            "server_inspect", {"check": "system_health_and_gpu"}, '{"cpu_load": "1.1", "mem": "22Gi/200Gi", "gpu_vram": "160Gi/192Gi", "disk": "45%"}',
            "memory_store", {"key": "last_server_audit", "value": "CPU负载1.1, 内存22/200G, GPU显存160/192G, 磁盘45%, 状态正常"}, '{"saved": true, "key": "last_server_audit"}',
            "全自动巡检与归档已完成：\n1. **服务器与 GPU**：CPU 负载 `1.1`，内存 `22/200 GiB`，GPU 显存 `160/192 GiB`，磁盘 `45%`，一切正常。\n2. **长期记忆**：本次巡检摘要已自动存入 `last_server_audit`。",
        ),
        (
            "网站报 502 Bad Gateway 了，你统筹排查一下原因并给出修复步骤。",
            "ai_orchestrator", {"pipeline": ["server_inspect:nginx_error_log", "server_inspect:listening_ports", "security_auditor:config_check"], "goal": "diagnose_502"},
            '{"nginx_err": "connect() failed (111: Connection refused) to 127.0.0.1:8000", "port_8000_up": false}',
            "service_control", {"service": "app-backend", "action": "status_and_restart_plan", "require_confirmation": True},
            '{"status": "awaiting_user_confirmation", "command": "journalctl -u app-backend -n 50 && systemctl restart app-backend"}',
            "集成排障已定位根因：**Nginx 转发目标 `127.0.0.1:8000` 未监听（后端进程已退出）**，导致 502。\n建议先查看后端最后 50 行日志再重启服务：\n```bash\njournalctl -u app-backend -n 50 && systemctl restart app-backend\n```\n请确认是否授权执行恢复。",
        ),
        (
            "帮我集成调度：先上网查一下 Nginx 最新安全版本，再对比我们服务器当前版本看要不要升级。",
            "web_search", {"query": "Nginx latest stable version release"},
            '{"ok": true, "results": [{"title": "nginx.org", "snippet": "nginx-1.26.2 stable version has been released with security fixes."}]}',
            "server_inspect", {"check": "nginx_version"},
            '{"nginx_version": "1.24.0"}',
            "多工具协同比对完成：\n- **官方最新稳定版**：`Nginx 1.26.2`（含安全修复）\n- **本机当前版本**：`Nginx 1.24.0`\n建议在业务低峰期备份 `/etc/nginx` 后规划平滑升级，需要我帮你生成安全升级检查清单吗？",
        ),
        (
            "统筹调用计算器和代码沙箱：帮我算一下如果每台服务器留 20% 显存余量，4 张 192G 卡实际可用多少 GB，并用 Python 验证。",
            "calculator", {"expression": "4 * 192 * 0.8"},
            "614.4",
            "code_compiler", {"language": "python", "code": "print(round(4 * 192 * 0.8, 2))"},
            '{"exit_code": 0, "stdout": "614.4"}',
            "已调度计算器与 Python 沙箱双重验证：4 张 192 GB 卡各预留 20% 安全余量后，实际可用显存为 **`614.4 GB`**。",
        ),
        (
            "帮我调度安全审计模块检查一下这台服务器的 SSH 配置有没有常见加固隐患。",
            "ai_orchestrator", {"pipeline": ["server_inspect:sshd_config_summary", "security_auditor:ssh_hardening_check"], "goal": "audit_ssh_defense"},
            '{"permit_root_login": "yes", "password_auth": "yes", "port": 22}',
            "memory_store", {"key": "ssh_audit_todo", "value": "建议关闭PermitRootLogin与PasswordAuthentication，改用SSH密钥登录"},
            '{"saved": true, "key": "ssh_audit_todo"}',
            "合规安全审计完成，发现 2 项经典加固项：\n1. `PermitRootLogin yes` → 建议改为 `no`（禁止 root 直接登录）\n2. `PasswordAuthentication yes` → 建议在确认密钥登录可用后改为 `no`（防暴力破解）\n已将加固待办记入长期记忆 `ssh_audit_todo`，确认后我可生成无中断改配步骤。",
        ),
    ]
    for _ in range(110):
        for u, n1, a1, r1, n2, a2, r2, fa in orch_scenarios:
            rows.append(fmt_chain2(u, n1, a1, r1, n2, a2, r2, fa))

    # 5. Memory + Web Search + Core Knowledge preservation (so Ops-Agent stays smart on general queries too!)
    extra_tools = [
        ("记住主训练服务器代号是 node-192g，显存 192G。", "memory_store", {"key": "server_node_192g", "value": "主训练服务器，AMD 192G 显存"}, '{"saved": true}', "已将主训练服务器 `node-192g`（AMD 192G 显存）存入运维长期记忆。"),
        ("查一下我之前记的主训练服务器配置是什么？", "memory_recall", {"query": "node-192g"}, '{"found": true, "matches": [{"key": "server_node_192g", "value": "主训练服务器，AMD 192G 显存"}]}', "根据长期记忆，你的主训练服务器代号为 `node-192g`，配置为 AMD 192G 显存。"),
        ("今天北京天气怎么样？", "web_search", {"query": "北京 今日天气"}, '{"ok": true, "results": [{"title": "北京天气", "snippet": "晴转多云，-2℃ 至 7℃。"}]}', "根据联网查询结果，北京今日晴转多云，气温约 -2℃ 至 7℃。"),
    ]
    for _ in range(90):
        for u, tn, ta, tr, fa in extra_tools:
            rows.append(fmt_tool(u, tn, ta, tr, fa))

    rng.shuffle(rows)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for t in rows:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    print(f"OPS_AGENT_DATASET_BUILT! rows={len(rows)} sec={time.monotonic()-t0:.1f}s -> {OUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
