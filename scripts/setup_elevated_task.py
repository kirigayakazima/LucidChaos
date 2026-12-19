"""One-time setup: register an on-demand, highest-privilege Scheduled Task for LucidChaos.

Why: the game runs at High integrity (UIPI); a Medium-integrity bot cannot PostMessage keys
(error 5) or PrintWindow its window. Running `python -m lucid_chaos.main` directly self-elevates
via ShellExecuteW("runas") and shows a UAC prompt every time.

After running this script ONCE as administrator (one UAC click), start/stop the bot with:
    schtasks /Run /TN LucidChaosBot
    schtasks /End /TN LucidChaosBot
No further UAC prompts.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASK_NAME = "LucidChaosBot"


def main() -> int:
    try:
        import ctypes
        if not ctypes.windll.shell32.IsUserAnAdmin():
            print("请以管理员身份运行本脚本（右键 PowerShell -> 以管理员身份运行，或使用计划任务/提权终端）。")
            return 2
        import win32com.client

        user = f"{os.environ.get('USERDOMAIN')}\\{os.environ.get('USERNAME')}"
        xml = f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>LucidChaos elevated headless runner (on-demand, no UAC)</Description></RegistrationInfo>
  <Triggers />
  <Principals><Principal id="Author"><UserId>{user}</UserId><LogonType>InteractiveToken</LogonType><RunLevel>HighestAvailable</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>false</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings><StopOnIdleEnd>false</StopOnIdleEnd><RestartOnIdle>false</RestartOnIdle></IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec><Command>C:\\Python314\\python.exe</Command><Arguments>-u -m lucid_chaos.main</Arguments><WorkingDirectory>{ROOT}</WorkingDirectory></Exec>
  </Actions>
</Task>"""
        svc = win32com.client.Dispatch("Schedule.Service")
        svc.Connect()
        svc.GetFolder("\\").RegisterTask(TASK_NAME, xml, 6, None, None, 3)
        print(f"已注册计划任务 {TASK_NAME}（按需启动，最高权限，无触发器）。")
        print(f"启动: schtasks /Run /TN {TASK_NAME}")
        print(f"停止: schtasks /End /TN {TASK_NAME}")
        return 0
    except Exception as e:  # noqa: BLE001
        print("注册失败:", repr(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
