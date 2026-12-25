# Two-camera Windows recording

This local setup uses the Windows checkout with migration 0007_camera_configuration. The cameras are registered through the administrator interface with unique Authorized RTSP paths. The normal start command reads a DPAPI-encrypted profile from %LOCALAPPDATA%\JarvisTrace\cameras.dpapi under the Windows user who enrolled the cameras. Keep this file private. The file is outside Git. Use the same Windows account and reserve the two camera addresses in the router. A changed IP or unexpected network adapter address blocks publishing to protect camera passwords.

Run from the checkout root in PowerShell. Keep the start window open.

~~~powershell
.\.venv\Scripts\python.exe -m src.demo_windows start
~~~

Open http://127.0.0.1:8770/ and sign in. Under Search footage choose CAM-01 or CAM-02. Refresh the page if a new recording has not appeared. Check Manage recordings → Processing for queued and failed segments. Search results are suggestions. A camera without a usable crop in one of its indexed RTSP recordings falls back to the existing frame ranking for that scope.

Stop the launcher from another PowerShell window before shutting down Windows.

~~~powershell
.\.venv\Scripts\python.exe -m src.demo_windows stop
~~~

The launcher reconnects cameras when restarted and retries disconnected publishers. It does not install a boot task. A video simulation or smoke run skips physical publishers. Existing recordings remain when stopped. Keep the laptop awake, connected and powered. The original preview helper is unnecessary after enrollment.

FFmpeg reads stream1 over TCP, strips audio and publishes only H.264 on loopback. NVENC produces constant-rate working recordings for this build. Resampling can drop or repeat frames. Keep original exports separate for research. Recording stops during restarts. The last short segment may take time to register. If a worker is interrupted, its expired job lease can take 15 minutes to recover. Never register an open file manually.

Full-frame embeddings use original decoded RGB, while new full-frame previews are at most 512 pixels wide. Monitor disk space. Both relay staging and managed copies use storage. No automatic deletion is configured. The publishers pause below 30 GiB free on the project drive and retry at one-minute intervals. Already queued work can still consume space. The local control API and relay are intended only for a trusted single-user workstation. Do not expose their ports.
