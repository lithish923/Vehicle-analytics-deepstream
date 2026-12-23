# pipeline_builder.py

import sys
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst
import configparser
import math
import pyds  # <-- IMPORT PYDS for memory type constants

from src.common.platform_info import PlatformInfo
from src import config

def cb_newpad(decodebin, decoder_src_pad, data):
    """Callback to link decoder src pad to source bin ghost pad."""
    caps = decoder_src_pad.get_current_caps()
    gststruct = caps.get_structure(0)
    gstname = gststruct.get_name()
    source_bin = data
    features = caps.get_features(0)

    if gstname.find("video") != -1:
        if features.contains(config.GST_CAPS_FEATURES_NVMM):
            bin_ghost_pad = source_bin.get_static_pad("src")
            if not bin_ghost_pad.set_target(decoder_src_pad):
                sys.stderr.write(f"Failed to link decoder src pad to source bin ghost pad for {source_bin.name}\n")
        else:
            sys.stderr.write("Error: Decodebin did not pick NVIDIA decoder plugin.\n")

def create_source_bin(index, uri):
    """Creates a source GstBin for a given URI."""
    bin_name = f"source-bin-{index:02d}"
    nbin = Gst.Bin.new(bin_name)
    if not nbin:
        sys.stderr.write(f"Unable to create source bin {bin_name}\n")
        return None

    uri_decode_bin = Gst.ElementFactory.make("uridecodebin", f"uri-decode-bin-{index}")
    if not uri_decode_bin:
        sys.stderr.write("Unable to create uridecodebin\n")
        return None
        
    uri_decode_bin.set_property("uri", uri)
    uri_decode_bin.connect("pad-added", cb_newpad, nbin)

    Gst.Bin.add(nbin, uri_decode_bin)
    bin_pad = nbin.add_pad(Gst.GhostPad.new_no_target("src", Gst.PadDirection.SRC))
    if not bin_pad:
        sys.stderr.write(f"Failed to add ghost pad in source bin {bin_name}\n")
        return None
    return nbin

def build_pipeline(number_sources, args):
    """Creates, configures, and links all GStreamer elements."""
    platform_info = PlatformInfo()
    is_live = any(uri.find("rtsp://") == 0 for uri in args[1:])

    # Create Pipeline element
    pipeline = Gst.Pipeline()
    if not pipeline:
        sys.stderr.write("Unable to create Pipeline\n")
        return None, None

    # Create and configure streammux
    streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
    pipeline.add(streammux)

    for i in range(number_sources):
        source_bin = create_source_bin(i, args[i + 1])
        if not source_bin:
            return None, None
        pipeline.add(source_bin)
        padname = f"sink_{i}"
        sinkpad = streammux.get_request_pad(padname)
        if not sinkpad:
            sys.stderr.write(f"Unable to create sink pad {padname}\n")
            return None, None
        srcpad = source_bin.get_static_pad("src")
        if not srcpad:
            sys.stderr.write("Unable to create src pad\n")
            return None, None
        srcpad.link(sinkpad)

    # Create all pipeline elements
    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    tracker = Gst.ElementFactory.make("nvtracker", "tracker")
    nvvidconv_for_analytics = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv_for_analytics")
    caps_for_analytics = Gst.ElementFactory.make("capsfilter", "caps_for_analytics")
    nvanalytics = Gst.ElementFactory.make("nvdsanalytics", "analytics")
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "nvtiler")
    # I've renamed 'convertor' to be more descriptive
    nvvidconv_for_osd = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv_for_osd") 
    nvosd = Gst.ElementFactory.make("nvdsosd", "onscreendisplay")
    
    if platform_info.is_platform_aarch64() or platform_info.is_integrated_gpu():
        sink = Gst.ElementFactory.make("nv3dsink", "nv3d-sink")
    else:
        sink = Gst.ElementFactory.make("nveglglessink", "nvvideo-renderer")

    if not all([pipeline, streammux, pgie, tracker, nvvidconv_for_analytics, caps_for_analytics, 
                nvanalytics, tiler, nvvidconv_for_osd, nvosd, sink]):
        sys.stderr.write("One or more elements could not be created. Exiting.\n")
        return None, None

    # Configure element properties
    if is_live: streammux.set_property('live-source', 1)
    streammux.set_property('width', config.MUXER_OUTPUT_WIDTH)
    streammux.set_property('height', config.MUXER_OUTPUT_HEIGHT)
    streammux.set_property('batch-size', number_sources)
    streammux.set_property('batched-push-timeout', config.MUXER_BATCH_TIMEOUT_USEC)
    
    pgie.set_property('config-file-path', config.PGIE_CONFIG_FILE)
    pgie.set_property("batch-size", number_sources)
    
    tracker_config = configparser.ConfigParser()
    tracker_config.read(config.TRACKER_CONFIG_FILE)
    for key, value in tracker_config['tracker'].items():
        if key == 'tracker-width': tracker.set_property('tracker-width', int(value))
        elif key == 'tracker-height': tracker.set_property('tracker-height', int(value))
        elif key == 'gpu-id': tracker.set_property('gpu_id', int(value))
        else: tracker.set_property(key, value)

    caps_for_analytics.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA"))
    nvanalytics.set_property("config-file", config.NVDSANALYTICS_CONFIG_FILE)
    
    tiler.set_property("rows", int(math.sqrt(number_sources)))
    tiler.set_property("columns", int(math.ceil(number_sources / tiler.get_property("rows"))))
    tiler.set_property("width", config.TILED_OUTPUT_WIDTH)
    tiler.set_property("height", config.TILED_OUTPUT_HEIGHT)
    
    nvosd.set_property('process-mode', config.OSD_PROCESS_MODE)
    nvosd.set_property('display-text', config.OSD_DISPLAY_TEXT)
    sink.set_property("qos", 0)

    # #################################################################################
    # <--- START OF CRITICAL FIX: Set Memory Type for CPU access on dGPU --->
    # On Jetson (integrated GPU), memory is already unified. This is for dGPU systems.
    if not platform_info.is_integrated_gpu():
        print("dGPU system detected, setting memory type to 'NVBUF_MEM_CUDA_UNIFIED'")
        mem_type = int(pyds.NVBUF_MEM_CUDA_UNIFIED)
        streammux.set_property("nvbuf-memory-type", mem_type)
        nvvidconv_for_analytics.set_property("nvbuf-memory-type", mem_type)
        tiler.set_property("nvbuf-memory-type", mem_type)
        nvvidconv_for_osd.set_property("nvbuf-memory-type", mem_type)
    # <--- END OF CRITICAL FIX --->
    # #################################################################################


    # Add elements to the pipeline and link them
    print("Adding elements to Pipeline")
    elements = [pgie, tracker, nvvidconv_for_analytics, caps_for_analytics, nvanalytics, 
                tiler, nvvidconv_for_osd, nvosd, sink]
    for element in elements:
        pipeline.add(element)

    print("Linking elements in the Pipeline")
    streammux.link(pgie)
    pgie.link(tracker)
    # Link through the new converter to prepare buffer for analytics
    tracker.link(nvvidconv_for_analytics)
    nvvidconv_for_analytics.link(caps_for_analytics)
    caps_for_analytics.link(nvanalytics)
    # Continue the rest of the pipeline
    nvanalytics.link(tiler)
    tiler.link(nvvidconv_for_osd)
    nvvidconv_for_osd.link(nvosd)
    nvosd.link(sink)
    
    return pipeline, nvanalytics