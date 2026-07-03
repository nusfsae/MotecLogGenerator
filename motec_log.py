import datetime
import os
import numpy as np
import struct
from data_log import DataLog, Message, Channel
from ldparser.ldparser import ldVehicle, ldVenue, ldEvent, ldHead, ldChan, ldData, \
    write_ldx_beacons

class MotecLog(object):
    """ Handles generating a MoTeC .ld file from log data.

    This utilizes the ldparser library for packing all the meta data and channel data into the
    correct binary format. Some functionality and information (e.g. pointer constants below) was
    missing from the ldparser library, so this class servers as a wrapper to fill in the gaps.

    This operates on containers from the data_log library.
    """
    # Pointers to locations in the file where data sections should be written. These have been
    # determined from inspecting some MoTeC .ld files, and were consistent across all files.
    EVENT_PTR = 1762
    VENUE_PTR = 4918
    VEHICLE_PTR = 8020
    HEADER_PTR = 11336

    CHANNEL_HEADER_SIZE = struct.calcsize(ldChan.fmt)

    def __init__(self):
        self.driver = ""
        self.vehicle_id = ""
        self.vehicle_weight = 0
        self.vehicle_type = ""
        self.vehicle_comment = ""
        self.venue_name = ""
        self.event_name = ""
        self.event_session = ""
        self.long_comment = ""
        self.short_comment = ""
        self.datetime = datetime.datetime.now()

        # File components from ldparser
        self.ld_header = None
        self.ld_channels = []

        # Optional end-of-lap beacon timestamps in microseconds since log
        # start. When populated, MotecLog.write emits a matching .ldx sidecar
        # so MoTeC i2 can split the log into laps.
        self.lap_times_us = []

    def initialize(self):
        """ Initializes all the meta data for the motec log.

        This must be called before adding any channel data.
        """
        ld_vehicle = ldVehicle(self.vehicle_id, self.vehicle_weight, self.vehicle_type, \
            self.vehicle_comment)
        ld_venue = ldVenue(self.venue_name, self.VEHICLE_PTR, ld_vehicle)
        ld_event = ldEvent(self.event_name, self.event_session, self.long_comment, \
            self.VENUE_PTR, ld_venue)

        self.ld_header = ldHead(self.HEADER_PTR, self.HEADER_PTR, self.EVENT_PTR, ld_event, \
            self.driver, self.vehicle_id, self.venue_name, self.datetime, self.short_comment, \
            self.event_name, self.event_session)

    def add_channel(self, log_channel):
        """ Adds a single channel of data to the motec log.

        log_channel: data_log.Channel
        """
        # Determine our file pointers
        if self.ld_channels:
            meta_ptr = self.ld_channels[-1].next_meta_ptr
            prev_meta_ptr = self.ld_channels[-1].meta_ptr
        else:
            # First channel needs the previous pointer zero'd out
            meta_ptr = self.HEADER_PTR
            prev_meta_ptr = 0

        # Channel specs
        data_len = len(log_channel.messages)
        data_type = np.float32 if log_channel.data_type is float else np.int32
        freq = max(1, int(round(log_channel.avg_frequency())))
        shift = 0
        multiplier = 1
        scale = 1

        # CSV parsing records the maximum decimal precision observed for
        # each channel. Preserve it so generated logs display fractional
        # values correctly in MoTeC i2.
        decimals = log_channel.decimals

        ld_channel = ldChan(None, meta_ptr, prev_meta_ptr, 0, 0, data_len, \
            data_type, freq, shift, multiplier, scale, decimals, log_channel.name, "", \
            log_channel.units)

        metadata_size = ld_channel.metadata_size()
        self.ld_header.data_ptr += metadata_size
        for existing_channel in self.ld_channels:
            existing_channel.data_ptr += metadata_size

        if self.ld_channels:
            data_ptr = self.ld_channels[-1].data_ptr + self.ld_channels[-1]._data.nbytes
        else:
            data_ptr = self.ld_header.data_ptr

        ld_channel.data_ptr = data_ptr
        ld_channel.next_meta_ptr = meta_ptr + metadata_size

        # Add in the channel data. Build the numpy array in one shot rather than
        # growing it sample-by-sample (np.append in a loop is O(N^2)); count=
        # lets numpy preallocate and convert dtypes in bulk.
        ld_channel._data = np.fromiter(
            (msg.value for msg in log_channel.messages),
            dtype=data_type, count=data_len,
        )

        # Add the ld channel and advance the file pointers
        self.ld_channels.append(ld_channel)

    def add_all_channels(self, data_log):
        """ Adds all channels from a DataLog to the motec log.

        data_log: data_log.DataLog
        """
        for channel_name, channel in data_log.channels.items():
            self.add_channel(channel)

    def write(self, filename):
        """ Writes the motec log data to disc. """
        # Check for the presence of any channels, since the ldData write() method doesn't
        # gracefully handle zero channels
        if self.ld_channels:
            ld_data = ldData(self.ld_header, self.ld_channels)

            # Need to zero out the final channel pointer
            ld_data.channs[-1].next_meta_ptr = 0

            ld_data.write(filename)
        else:
            with open(filename, "wb") as f:
                self.ld_header.write(f, 0)

        # If lap beacons were supplied, write a same-basename .ldx sidecar so
        # MoTeC i2 can split the log into laps. The .ld data itself is
        # unaffected; the .ldx only carries the end-of-lap BCN markers.
        if self.lap_times_us:
            ldx_filename = os.path.splitext(filename)[0] + ".ldx"
            write_ldx_beacons(ldx_filename, self.lap_times_us)
