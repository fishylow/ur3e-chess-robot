FROM ros:jazzy-ros-base-noble
# The list of installed package versions is kept outside /opt/bridge, which compose.yaml mounts over.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-ur-robot-driver ros-jazzy-ur-moveit-config ros-jazzy-ur-calibration \
        ros-jazzy-moveit ros-jazzy-tf2-ros ros-jazzy-rmw-cyclonedds-cpp python3-numpy \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /usr/local/share/ur3e-chess-bridge \
    && dpkg-query -W > /usr/local/share/ur3e-chess-bridge/installed-packages.txt
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
WORKDIR /opt/bridge
COPY . /opt/bridge
ENTRYPOINT ["bash", "/opt/bridge/start.sh"]
