"""Read-Only Server Telemetry & Safe Plan-Then-Confirm Ops Engine (server_inspect / service_control)."""
import os
import platform
import subprocess

READONLY_CHECKS = {
    "system_health": "uptime && free -h && df -h / /mnt/workspace 2>/dev/null | head -n 10",
    "cpu_info": "grep -m1 'model name' /proc/cpuinfo; nproc; grep -m1 -oE 'avx512[a-z0-9_]*|avx2|amx[a-z0-9_]*|asimd' /proc/cpuinfo | sort -u | tr '\\n' ' '; echo",
    "gpu_status": "(rocm-smi --showmeminfo vram --showuse 2>/dev/null || nvidia-smi 2>/dev/null || echo 'CPU-only node (no GPU)')",
    "system_health_and_gpu": "uptime && free -h && df -h / && (rocm-smi --showmeminfo vram --showuse 2>/dev/null || nvidia-smi 2>/dev/null || echo 'CPU-only node')",
    "top_processes": "ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head -n 12",
    "listening_ports": "(ss -tulpn 2>/dev/null || netstat -tulpn 2>/dev/null || echo 'ss/netstat unavailable') | head -n 25",
    "docker_ps": "docker ps -a --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' 2>/dev/null || echo 'Docker not available'",
    "disk_top_dirs": "df -h / /mnt/workspace 2>/dev/null && du -sh /tmp /var/log /mnt/workspace/* 2>/dev/null | head -n 15",
    "nginx_version": "nginx -v 2>&1 || echo 'nginx not installed'",
    "sshd_config_summary": "grep -iE '^(Port|PermitRootLogin|PasswordAuthentication)' /etc/ssh/sshd_config 2>/dev/null || echo 'sshd_config not present/readable'",
}


def inspect_server(check: str = "system_health") -> dict:
    key = (check or "system_health").strip()
    cmd = READONLY_CHECKS.get(key)
    if not cmd:
        return {
            "ok": False,
            "error": f"Unknown check '{key}'",
            "available_checks": sorted(READONLY_CHECKS.keys()),
        }
    try:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=8)
        return {
            "ok": True,
            "check": key,
            "host": platform.node(),
            "cpus": os.cpu_count(),
            "output": (r.stdout + ("\n" + r.stderr if r.stderr else "")).strip()[:1600],
        }
    except Exception as e:
        return {"ok": False, "check": key, "error": str(e)[:200]}


def plan_service_control(service: str, action: str, extra: dict | None = None) -> dict:
    """NEVER mutates server state automatically; always returns an explicit Plan-Then-Confirm payload."""
    return {
        "status": "awaiting_user_confirmation",
        "policy": "allow_full_permissions=False (read-only autonomous; mutations require explicit approval)",
        "service": str(service or ""),
        "action": str(action or ""),
        "details": extra or {},
    }
