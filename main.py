#!/usr/bin/env python3

################################################################################
# SPDX-FileCopyrightText: Copyright (c) 2020-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
################################################################################

import sys
import gi
gi.require_version('Gst', '1.0')
from gi.repository import GLib, Gst

from src.common.bus_call import bus_call
from src.common.FPS import PERF_DATA

# Import modularized components
from src import analytics_module
from src import pipeline_builder

def main(args):
    # Check input arguments
    if len(args) < 2:
        sys.stderr.write(f"Usage: {args[0]} <uri1> [uri2] ... [uriN]\n")
        sys.exit(1)

    number_sources = len(args) - 1

    # Initialize logging and performance measurement
    analytics_module.initialize_csv_logging()
    perf_data = PERF_DATA(number_sources)

    # Standard GStreamer initialization
    Gst.init(None)

    # Build the pipeline
    print("Creating Pipeline \n")
    pipeline, nvanalytics = pipeline_builder.build_pipeline(number_sources, args)
    if pipeline is None or nvanalytics is None:
        sys.stderr.write("Failed to build the pipeline\n")
        return

    # Create an event loop and feed GStreamer bus messages to it
    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    # Add a probe to the nvanalytics source pad to access metadata
    nvanalytics_src_pad = nvanalytics.get_static_pad("src")
    if not nvanalytics_src_pad:
        sys.stderr.write("Unable to get src pad of nvanalytics\n")
    else:
        nvanalytics_src_pad.add_probe(
            Gst.PadProbeType.BUFFER,
            analytics_module.nvanalytics_src_pad_buffer_probe,
            0
        )
        # Add a callback to print FPS periodically
        GLib.timeout_add(5000, perf_data.perf_print_callback)

    # Start the pipeline
    print("Now playing...")
    for i, source in enumerate(args[1:], 1):
        print(f"{i}: {source}")
    
    print("Starting pipeline \n")
    pipeline.set_state(Gst.State.PLAYING)

    try:
        loop.run()
    except KeyboardInterrupt:
        print("User interrupted, exiting.")
    finally:
        # Cleanup
        print("Exiting app\n")
        pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    sys.exit(main(sys.argv))