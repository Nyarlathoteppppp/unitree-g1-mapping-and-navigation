# G1 已知地图定点导航

用 MID-360 的点云和同一台雷达的 IMU 建图。在地图上登记**机器人停靠位置**和朝向，操作员选择名称后，程序先确认自己在哪张图、哪个位置，再规划到目标。相机、语义模型和语音识别都不在这条控制链上。没有机载文件、场地地图或点位表也能跑合成测试。

## 先分清页面的作用

| 启动方式 | 位置来源 | 点选后发生什么 |
|---|---|---|
| `lidar station --start X Y` | 手动起点 | 在底图上预览。可放置或移除一个半径 0.4 m 的圆形障碍。 |
| `lidar locate --bag …` | 原速回放两路历史数据 | 按回放中的位置和雷达观测重算路线。 |
| `lidar locate --stdin` | 机载机通过 SSH 发回两路数据 | 本机只读定位和预览，可选择保存 ROS 2 包。 |
| `lidar onboard` | 在 G1 机身读取本地 DDS | 底图、匹配、路线重算、可选录包及网页服务全部在机身。只读。 |
| `lidar station --observe` | Linux 导航进程 | 显示实时位置、FSM 和配置，点击时仅按保存的地图预览。 |
| `lidar station --dispatch` | Linux 导航进程和独立运动适配器 | 现场已启用运动时，单击地点就会提交任务，可能立即走动。停止键撤销本次行走许可和目标。 |

前三种可在 Mac 上用。所有页面只监听本机环回地址。`locate` 和 `onboard` 中，粉红格表示相对底图新增的障碍，薄荷绿表示新观测到的空地，橙色表示落差。选点后随状态更新重新计算预览。通道被挡时保留选择、清空路线，清障后可再次显示。定位失效或状态请求超时会清除选择，恢复后要重新选点。新观测不会写回磁盘底图。

## 1　建图并留存一套可重用的地图

从仓库根目录启动。依赖见[部署手册](deployment.md)。若已有编译好的同版本环境可跳过前两行。`BAG` 指向含 `metadata.yaml` 和数据文件的 ROS 2 录包目录，`OUT` 必须尚不存在。

```bash
bash realtime/run.sh setup
bash realtime/run.sh build
BAG=/path/to/rosbag2
OUT="$PWD/first-map"
bash realtime/run.sh lidar build "$BAG" "$OUT" --imu-delay 0.005 --rosbag
cat "$OUT/summary.json"
jq -r .home "$OUT/maps/maps.json"
```

- 默认读取 `/utlidar/cloud_livox_mid360` 的 `sensor_msgs/msg/PointCloud2` 及 `/utlidar/imu_livox_mid360` 的 `sensor_msgs/msg/Imu`。话题不同可传 `--cloud` 和 `--imu`。点云仍须符合[支持的点字段与时间语义](../../realtime/sensors/bag.py)。
- `--imu-delay` 以秒计，从 IMU 时间戳扣除一次。这里的 5 ms 来自一段 G1 录包的回放配置，未对其他机器标定。省略时使用[默认配置](../../realtime/config/g1.py)的 8.7 ms。IMU 发布周期与时钟偏差是两个量。
- `maps/` 含三维配准所需的关键帧和导航栅格，必须整目录保留。`map.html` 可离线查看栅格和读取坐标，`map.yaml` 与 `map.pgm` 是 Nav2 三值图，障碍和落差均为占用。`summary.json` 记录两路输入、有效帧和分辨率。
- `--rosbag` 额外写出 `replay/`，含 `/tf`、`/odom` 和 720 束投影 `/scan`。投影只保留地面以上 6 cm 至 1.40 m 的点，未命中以 NaN 表示。这是比较坐标系与二维规划的派生包，另存未经处理的原包。尚未在 Nav2 真机栈上验收。

## 2　配置站位，离线核对

在 `map.html` 里找到地面上能完整站立、进出和转向的位置，按米记录 x、y。以下为示例数字，使用前按自己的图修改。`yaw` 单位为弧度，绕 +Z 逆时针为正，`null` 表示不要求终点朝向。新地图必须重新核对点位和坐标系。

```bash
MAP="$OUT/maps"
PLACES="$OUT/places.json"
jq -n --arg frame "$(jq -r .home "$MAP/maps.json")" '{
  frame: $frame,
  places: {
    "前台": {"x": 1.2, "y": 0.4, "yaw": 0.0, "aliases": ["去前台"]},
    "茶水区": {"x": 2.0, "y": -0.8, "yaw": null, "aliases": ["去茶水区"]}
  }
}' > "$PLACES"
bash realtime/run.sh goto-place "$PLACES" 去前台
bash realtime/run.sh lidar plan "$MAP" "$OUT/route-a" --start 0 0 --place "$PLACES" 去前台
bash realtime/run.sh lidar plan "$MAP" "$OUT/route-b" --start 0 0 --goal 1.2 0.4 --planner dijkstra
bash realtime/run.sh lidar station "$MAP" "$PLACES" --start 0 0 --port 18763
```

打开 [离线页面](http://127.0.0.1:18763/)。CLI 规划输出 `route.csv` 和 `route.html`。默认用考虑净空代价的 A*，可用 Dijkstra 做同图对照。两端须在已知空地，当前栅格的最小净空为 0.26 m。贴墙、被挡或存在落差时先核对现场，程序不会把点自动吸附到邻格。该阈值无法保证手臂、脚尖或包裹都能通过。

网页和 `goto-place` 只解析点位名或精确别名。语音识别或模型可以在上游生成已登记的名称，目标坐标和朝向由服务端文件提供。更换点位文件后重启页面服务。`goto-place` 默认只显示解析结果，附加 `--send` 会尝试真实提交。

## 3　只读定位和原始采集

### 在机身计算，只转发网页

在 G1 开发机上准备 Linux 本机架构的导航核心，以及可导入原厂 SDK 和 CycloneDDS 0.10.x 的订阅环境。可以使用两个 Python 环境。将 `maps/` 整个目录和点位 JSON 放到机身，路径指向机载文件。确认原厂驱动正在发布 MID-360 两路数据，网卡和域与实测对应。

```bash
# 在机载机的项目根目录
export MAP=/path/to/maps PLACES=/path/to/places.json
export G1_DDS_PYTHON=/path/to/dds/bin/python
bash realtime/run.sh lidar onboard "$MAP" "$PLACES" --iface eth0 --domain 0 \
  --port 18766 --imu-delay 0.005 --output "$HOME/g1-log/$(date +%Y%m%d-%H%M%S)" --record
```

如两套依赖在同一环境，可省去 `G1_DDS_PYTHON`。不录原包时去掉 `--record`。每次用新目录，`定位.jsonl` 记定位状态，`diagnostics.log` 记订阅和网页诊断。收到首条原始消息后才创建 `MID360/`。正常退出请按一次 Ctrl+C，等待写包结束。中断 SSH 后核查机身进程及录包，突然断电无法保证收尾。若希望断开操作电脑时仍保持订阅，直接在机载终端启动进程，SSH 仅转发网页。

加 `--announce` 可让机载扬声器在首次有效匹配底图时播报「加载完成」。默认关闭。播报由机身触发，无需打开网页。同一进程内刷新页面或失跟后重新定位都不会重复播报。音频 SDK 在独立进程运行，页面显示的是提交结果。播报不表示已获得运动权限。

机载录包和电脑端录包均以收到首条消息时的系统时间为起点，后续间隔用本机单调时钟计算，避免系统校时使回放顺序颠倒。原始 CDR 里的传感器时间戳保持不变。包时间包含传输和处理延迟，比较传感器同步性时应读取消息内部的时间戳。

```bash
# 在操作员电脑，G1_HOST 是已核验的 SSH 主机
ssh -N -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=yes \
  -L 127.0.0.1:18766:127.0.0.1:18766 "$G1_HOST"
```

打开[机载只读页](http://127.0.0.1:18766/)。两端使用同一端口，保留请求来源核对。浏览器通过 `GET /api/map` 取得底图图像和站位，通过 `GET /api/status` 取得位置和变化格。选点后页面同源发送 `POST /api/status`，正文为 `{"preview":"前台"}`。服务端在同一份观测快照上推算路径，返回 `preview` 或 `blocked`。每个标签独立选择，关闭网页就停止该标签的路线请求。机身不会产生导航任务、调用运控接口或切换 FSM。网页仍能显示部分私有地图和地点信息。

### 在操作员电脑回放或处理两路原始数据

```bash
bash realtime/run.sh lidar locate "$MAP" "$PLACES" --bag "$BAG" --offset 0 --imu-delay 0.005 --port 18765
```

在 [回放页面](http://127.0.0.1:18765/) 观察数据计数、估计帧龄和匹配状态。偏移量单位是秒。回放结束后页面保留状态，Ctrl+C 退出。一次录包回放验证的是一致性，换一天、换起点仍要重新测。

下列命令在**操作员电脑**运行。`G1_HOST` 填已经核验主机指纹的 SSH 地址。机载机使用干净的原厂 Python 环境，须有 `unitree_sdk2py` 和 CycloneDDS 0.10.x，独立读取脚本支持 Python 3.8。确认已有发布端和正确的网卡、域。避免混入其他 ROS 发行版的动态库。此脚本只订阅两路，不启动驱动、不写运动话题、不改 UDP 定向。

```bash
ssh -T -o StrictHostKeyChecking=yes "$G1_HOST" 'python3 -uB - --iface eth0 --domain 0' \
  < realtime/g1_adapter/lidar_stream.py |
  bash realtime/run.sh lidar locate "$MAP" "$PLACES" --stdin --imu-delay 0.005 --port 18764 \
    --record-bag "$OUT/field-01"
```

打开 [只读页面](http://127.0.0.1:18764/)。移除 `--record-bag` 便不录制。录包目录必须为新目录，开始接收消息才会创建。按 Ctrl+C 退出并等到终端报告录包已关闭。只保存成功传到接收端的消息。可以将其传给上面的 `--bag` 重放。

- 先核对两路都持续增长。旧样本约为 10 Hz 点云和 200 Hz IMU，双流有效载荷约 35.5 Mbit/s。只有 IMU 或只有点云时无法正常定位。检查实际报文、SSH 吞吐、丢帧、估计帧龄与消息时间差。Linux 可读 `/proc/sys/net/core/rmem_max` 和 `/proc/net/snmp` 中 UDP 的 `RcvbufErrors` 增量，先记录事实，脚本不会修改内核参数。
- 机器人保持稳定，查看定位箭头和墙、门、转角是否对得上。定位只在匹配成功且帧仍有效时显示。不能用在陌生场地盲走来促进匹配。只读双流没有关节、遥控器和 FSM。
- 在目标旁放置容易识别的障碍，点选核对绕行或拒绝。撤走后再次点选。保留各方向的原包，区分临时行人、长期家具和低矮障碍。候选地图离线更新，重新核对站位后再切换。

## 4　Linux 端只读联调

完整适配器和只读 SSH 管道有不同的依赖。按[适配器安装说明](g1-adapter.md)准备独立 Python 3.12、CycloneDDS 0.10.x、SDK 和 NumPy。核心使用本机架构编译的 `_core`。同一台 Linux 上各进程须共享用户、`/dev/shm` 和同一前缀。64 MiB 的独立容器共享内存连 odom 环形缓冲区都放不下。下例从仓库根目录运行，使用 Linux 上的绝对路径。

```bash
export G1_DDS_PYTHON=/path/to/dds/bin/python
export MAP=/path/to/maps PLACES=/path/to/places.json
export SESSION="$HOME/g1-check-01"
mkdir -p "$SESSION"
df -h /dev/shm
bash realtime/run.sh probe --iface eth0 --domain 0 --seconds 30 --out "$SESSION/probe.md"
```

先查看 probe 报告。确认雷达点云、同源 IMU、低层状态类型与频率。默认 `rt/lf/lowstate`。只有探测到正确类型的另一个实际发布端才更换 `--low-state`。接着在三个同环境终端分别执行下面三组命令。

```bash
# 终端 1，保持影子模式
bash realtime/run.sh adapter --iface eth0 --domain 0 --prefix g1check_ --log "$SESSION/commands.jsonl"

# 终端 2，自动启动 control 和 mapping
bash realtime/run.sh run --prefix g1check_ --map "$MAP" --max-speed 0.20 --max-turn 0.30 \
  --no-leg-odometry --no-restart --imu-delay 0.005 --log "$SESSION/runtime"

# 终端 3
bash realtime/run.sh status --prefix g1check_
bash realtime/run.sh lidar station "$MAP" "$PLACES" --observe --prefix g1check_ --port 18764
```

可用 `ssh -N -L 18764:127.0.0.1:18764 "$G1_HOST"` 转发同端口，先退出本机同端口的只读页面。检查 `control.adapter` 的 `shadow=true`、`permitted=false`、`sent=0`。页面展示控制器当前限速与延迟，数字是配置值。再核对 `mapping.localised`、`pose_fresh`、增长的 `scans` 和 `mapping.frame` 与点位表一致。未装载旧图也可能显示已定位。退出时依次停止页面、运行时和适配器。

这里先测纯雷达惯性定位。`--no-leg-odometry` 只关足端里程约束，仍读取腰姿、遥控和机身状态。去掉该参数可在相同路线上对照腿部约束。`--no-restart` 在子进程意外退出时结束本次运行，日志中保留 `child-exit.txt`。0.20 m/s 是水平合速度指令上限，0.30 rad/s 是角速度指令上限。实际机身速度和停车距离需要另测。

## 5　运动边界与排障

### 可选的采集状态

只在接入独立记录器的监督会话中，`GET /api/map` 可声明 `leg_capture: true`，并提供 `session_id` 和 `shadow`。此时页面从 `/api/status` 的 `legs` 字段读取两路 LowState 的帧数、最近帧年龄和频率，分别显示双路、单路、等待、停更或异常。两路对应 `low` 和 `lf`，各含 `count`、`hz` 和以秒计的 `age`。可用 `elapsed`、`bytes`、`timeline`、`events_ok` 报告时长、字节数和日志健康状况。

状态卡只说明采集情况。运动授权和低频状态的新鲜度由适配器及控制器独立检查。网页停止不结束采集。通用命令不会自行创建这个现场记录器，未声明时页面不展示采集卡。演练会话用 `exercise: true` 标明未采集。

### 提交、等待和停止

1. 先完成[适配器实机核实](g1-adapter.md#7-待实机核实)。现场操作员单独授权并启用运动后，使用 `bash realtime/run.sh lidar station "$MAP" "$PLACES" --dispatch --prefix g1check_ --port 18767`。本页没有启用运动或改变姿态的接口。影子适配器只允许观察。
2. 保持当前操作页在前台。单击目的地即提交，无需再次确认。切换地点会重新规划。任务回执仅表示收到目标，随后看地图和路径长度。当前站位、目标站位或中间通道无可用路线时会给出原因，条件恢复后可能自动续走。
3. 点击「停止导航」会分别向控制器请求解除本程序的行走许可，向规划器请求撤销目标。两路独立返回，不发阻尼、蹲站、关机等指令。回执只表示软件处理状态，必须现场确认实际停稳。任一回执缺失请立即由现场人员接管。需要重新行走时先确认旧任务已清空，再由现场人员重新启用。
4. 首次提交时由操作页接管心跳。连续 1.2 秒未收到该页心跳，控制进程会解除本程序的行走许可。只读查询和其他标签页不会续期，网络恢复后也不会自动重新授权。失联时规划器可能仍保留目标，重新启用前须检查并清除旧任务。不要用关闭网页代替停止键。1.2 秒是控制进程判断失联的阈值，不能当作实际停稳时间。

切换站点后，按任务编号核对进度。规划器已收到新目标、控制器仍在反馈上一趟时，网页显示「正在同步」，等两边的任务编号一致才显示到达或失败。若地图坐标系发生变化或停止回执丢失，请在原页重试「停止导航」。恢复连接或收到旧任务回执都不会自动解锁。

### 检查项

- 同一台 G1 上，手机显示走跑和 SDK 实际接收速度需要分开验证。缺少 `rt/sportmodestate` 时影子模式不会主动发运动 RPC 补查。当前控制器和适配器只允许 FSM 500、501、801。802 可观察，导航页不会自动切模式。另见[适配器实机核实清单](g1-adapter.md#7-待实机核实)。
- 网页使用最新状态携带的任务版本和机载时间。停止后，旧版任务请求会失效。建图进程重启后须重新提交命名任务。
- 定位用雷达惯性滤波和已存关键帧匹配。完整进程有合适的关节和接触观测时才可加入腿部约束。全局路径在已知可通行栅格上搜索，局部控制评估速度、制动、行人预测和净空，路断时等待并重算。雷达过期时运动监管进入保护状态。网页只传目标，不生成步态。
- 低速不保证无接触。合成 G1 办公室与横穿压力场景中出现过行人接触、脚踝撞上线槽和跌倒。先清空路线，挪走低矮杂物和线缆，隔离行人，核实操作者能接管。另测实际方向、转向、制动、遥控优先级和断流行为。无人值守和人群穿行尚未验收。
- 技术支持示例 [unitree_slam_nav](https://github.com/Magicgravel/unitree_slam_nav) 可参考 TF、栅格与 Nav2 分层。G1 的[官方速度接口](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/g1/loco/g1_loco_client.py)和[原厂 SLAM 接口仓库](https://github.com/unitreerobotics/unitree_slam)无法证明特定机器已开放全套导航。第三方 [Grove G1](https://github.com/Adyansh04/grove-g1#on-the-real-g1) 展示了存图、重定位、按目标导航的做法。此处使用仓库自己的实时控制链。

## 6　和 SLAM、Nav2 示例的对应关系

[教学工程](https://github.com/Magicgravel/unitree_slam_nav)里 Go2 的启动示例走在线建图，点选目标交给 Nav2。我们的场景已经有地图，需要先对上原来的坐标系。机身入口载入关键帧与栅格，等定位通过后才允许预览。

宇树另有 [G1 原厂 SLAM 示例](https://github.com/unitreerobotics/unitree_slam/blob/b3fc5ef20b7d931ad238997416199e27d68c8a31/example/src/keyDemo.cpp)。它经 `slam_operate` 保存 PCD、按初始位姿重定位、发送目标及暂停或恢复导航。这里的栅格和关键帧目录不能直接填入示例的 PCD 路径。示例客户端析构时会调用停止节点的函数，不适合用来只读探测。先检查现有发布端，单独核实设备上服务的可用性和地图坐标系。两套系统不要同时下发移动指令。

| 对照项 | 这个项目的做法 |
|---|---|
| 地图与坐标 | 导出 5 cm 三值栅格、原点、`map → odom → base_link → scan`、里程计和二维投影扫描，供独立对照。机身匹配仍需整个地图目录 |
| 规划和局部更新 | 教学配置的 NavFn 选择 Dijkstra，局部控制器是 DWB。这里的网页使用现有 C++ 栅格规划器，默认 A*。可用 `lidar plan --planner dijkstra` 在相同栅格和代价下对比搜索策略。两者都不等同于运行 Nav2 整套导航 |
| 障碍与运动 | 最新局部观测和保存的底图分层处理。观察页只画路径。完整导航进程还要评估局部速度、制动和可通行空间。未接入 Go2 的速度桥，也未套用其机器人尺寸和速度参数 |

NavFn 的开关含义见[插件说明](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/planners_plugins/configuring_navfn/)。离线重放估计的 TF 时，避免同时启动另一个发布相同变换的定位器。仅凭二维派生包无法复原原始点云和惯性观测。

## 7　离线回归

```bash
realtime/.venv/bin/python -B -m pytest -q -p no:cacheprovider \
  realtime/tests/test_{dispatch,web_watch,session_exit,sink_stop_race,slow_navigation,announcement,station,locate,onboard,obstacle_replan,places,nav2_map,nav2_replay,lidar,route_view,people,safety_and_planner,lio,stationary_relocalization,consistency,named_cancel,benchmarks}.py
node --test realtime/tests/station_observe.cjs
```

Linux 另用 `bash realtime/run.sh test` 检查共享内存、进程恢复和可选模块。合成测试使用独立域或内存替身。实际部署和完整传感器行为需要单独验证。
