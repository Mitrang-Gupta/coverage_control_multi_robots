Videos. Compress screen recordings before committing; GitHub rejects files over 100 MB.

    ffmpeg -i input.mp4 -vcodec libx264 -crf 28 -preset veryfast -vf "scale=1280:-2" -an output.mp4

- `gazebo_demo.mp4`          Gazebo run (owner: Mitrang Gupta)
- `robotarium_hardware.mp4`  Robotarium hardware run (owner: Tarunya Prasad)
