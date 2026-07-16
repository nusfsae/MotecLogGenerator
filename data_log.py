import cantools
import csv
import io
import math
import numpy as np
import re

class DataLog(object):
    """ Container for storing log data which contains a set of channels with time series data."""
    def __init__(self, name=""):
        self.name = name
        self.channels = {}

    def clear(self):
        self.channels = {}

    def add_channel(self, name, units, data_type, decimals, initial_message=None):
        msg = [] if not initial_message else [initial_message]
        self.channels[name] = Channel(name, units, data_type, decimals, msg)

    def add_array_channel(self, name, units, data_type, decimals, timestamps, values):
        self.channels[name] = Channel(name, units, data_type, decimals,
                                      timestamps=timestamps, values=values)

    def start(self):
        """ Returns the earliest timestamp from all existing channels [s]. """
        t = math.inf
        for name, channel in self.channels.items():
            t = min(t, channel.start())

        if t != math.inf:
            return t
        else:
            return 0.0

    def end(self):
        """ Returns the latest timestamp from all existing channels [s]. """
        end = 0
        for name, channel in self.channels.items():
            end = max(end, channel.end())

        return end

    def duration(self):
        """ Returns the duration of the log [s]. """
        return self.end() - self.start()

    def resample(self, frequency):
        """ Resamples all channels such that all messages occur at a fixed frequency.

        See the resample method of the Channel class for more details.
        """
        start = self.start()
        end = self.end()
        array_groups = {}
        non_array_channels = []
        for channel in self.channels.values():
            if channel.has_array_data():
                array_groups.setdefault(id(channel.timestamps), []).append(channel)
            else:
                non_array_channels.append(channel)

        for channels in array_groups.values():
            self.__resample_array_channels(channels, start, end, frequency)

        for channel in non_array_channels:
            channel.resample(start, end, frequency)

    def from_can_log(self, log_lines, can_db):
        """ Creates channels populated with messages from a candump file and can database.

        This will create a channel for each entry in the database that has messages present in the
        log.

        log_lines: iterable of candump log lines (recorded with 'candump' with '-l'), e.g. a
            file object opened for text reading
        can_db: cantools.database
        """
        self.clear()

        # Cache all the frame ids in the database for quick lookups
        known_ids = set()
        for msg in can_db.messages:
            known_ids.add(msg.frame_id)

        for line in log_lines:
            stamp, bus, id, data = self.__parse_can_log_line(line)

            if id not in known_ids:
                continue

            db_msg = can_db.get_message_by_frame_id(id)
            msg_decoded = can_db.decode_message(id, data)

            for msg, signal in zip(msg_decoded.items(), db_msg.signals):
                name = msg[0]
                value = msg[1]

                if name in self.channels:
                    self.channels[name].messages.append(Message(stamp, value))
                else:
                    self.add_channel(name, signal.unit, float, 3, Message(stamp, value))

    def from_csv_log(self, log_lines):
        """ Creates channels populated with messages from a CSV log file.

        This will create a channel for each column in the CSV file, with the name of that channel
        taken from the CSV header. Headers in the form "Name (unit)" will assign the MoTeC display
        unit for that channel. Any non numeric data will be ignored, and that channel will be
        removed. The first column of data must be time.

        log_lines: iterable of CSV log lines, e.g. a file object opened for text reading
        """
        self.clear()

        if not log_lines:
            return

        log_lines = self.__as_readable_stream(log_lines)
        header_line = log_lines.readline()
        if not header_line:
            return

        header = next(csv.reader([header_line]))
        channel_headers = header[1:]
        channel_specs = []
        for channel_header in channel_headers:
            name, units = self.__parse_channel_header(channel_header)
            unique_name = self.__unique_name(name, channel_specs)
            channel_specs.append((unique_name, units))

        try:
            data_start = log_lines.tell()
        except (AttributeError, OSError):
            remaining = log_lines.read()
            log_lines = io.StringIO(remaining)
            data_start = 0

        try:
            data = np.loadtxt(log_lines, delimiter=",", dtype=np.float64, ndmin=2,
                              comments=None)
        except ValueError:
            log_lines.seek(data_start)
            self.__from_csv_log_compat(log_lines, channel_specs)
            return

        no_data_rows = data.size == 0
        if no_data_rows:
            timestamps = np.asarray([], dtype=np.float64)
            data = np.empty((0, 1), dtype=np.float64)
        elif data.ndim == 1:
            data = data.reshape(1, -1)

        log_lines.seek(data_start)
        decimals, invalid_columns = self.__scan_csv_decimals(log_lines, len(channel_specs))

        if data.shape[1] == 0:
            timestamps = np.asarray([], dtype=np.float64)
        else:
            timestamps = np.asarray(data[:, 0], dtype=np.float64)

        for column_index, (name, units) in enumerate(channel_specs):
            if no_data_rows:
                self.add_array_channel(name, units, float, decimals[column_index],
                                       timestamps, np.asarray([], dtype=np.float64))
                continue

            if column_index in invalid_columns or column_index + 1 >= data.shape[1]:
                print("WARNING: Found non numeric values for channel %s, removing channel" % \
                    name)
                continue

            self.add_array_channel(name, units, float, decimals[column_index],
                                   timestamps, data[:, column_index + 1])

    def from_accessport_log(self, log_lines):
        """ Creates channels populated with messages from a COBB Accessport CSV log file.

        This will create a channel for each column in the CSV file, with the name and units of that
        channel taken from the CSV header. Any non numeric data will be ignored, and that channel
        will be removed.

        log_lines: iterable of CSV log lines, e.g. a file object opened for text reading
        """

        self.from_csv_log(log_lines)

        # Accessport logs have a column for AP info which is not of any value so we'll delete it
        for key in list(self.channels.keys()):
            if "AP Info" in key:
                del self.channels[key]
                break

    @staticmethod
    def __parse_can_log_line(line):
        """ Extracts the timestamp, bus, arbitration id, and data from a single line in a can log file
        recorded with candump -l.
        """
        stamp, bus, msg = line.split()
        stamp = float(stamp[1:-1])
        id, data = msg.split("#")
        id = int(id, 16)
        data = bytearray.fromhex(data)

        return stamp, bus, id, data

    @staticmethod
    def __parse_channel_header(header):
        header = header.strip()
        match = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", header)
        if match:
            name = match.group(1).strip()
            units = match.group(2).strip()
        else:
            name = header
            units = ""

        if not name:
            name = header

        return name, units

    @staticmethod
    def __as_readable_stream(log_lines):
        if hasattr(log_lines, "readline"):
            return log_lines

        return io.StringIO("".join(log_lines))

    @staticmethod
    def __unique_name(name, channel_specs):
        existing_names = set(spec[0] for spec in channel_specs)
        unique_name = name
        suffix = 2
        while unique_name in existing_names:
            unique_name = "%s %d" % (name, suffix)
            suffix += 1

        return unique_name

    @staticmethod
    def __decimal_places(value_text):
        value_text_split = value_text.split(".")
        return 0 if len(value_text_split) == 1 else len(value_text_split[1])

    def __scan_csv_decimals(self, log_lines, num_channels):
        decimals = [0] * num_channels
        invalid_columns = set()
        rows = csv.reader(log_lines)

        for values in rows:
            if not values:
                continue

            for i in range(num_channels):
                try:
                    val_text = values[i + 1]
                except IndexError:
                    invalid_columns.add(i)
                    continue

                decimals_present = self.__decimal_places(val_text)
                if decimals_present > decimals[i]:
                    decimals[i] = decimals_present

        return decimals, invalid_columns

    def __from_csv_log_compat(self, log_lines, channel_specs):
        rows = csv.reader(log_lines)
        timestamps = []
        channel_values = [[] for _ in channel_specs]
        decimals = [0] * len(channel_specs)
        active = [True] * len(channel_specs)

        for values in rows:
            if not values:
                continue

            t = float(values[0])
            timestamps.append(t)

            for i, (name, units) in enumerate(channel_specs):
                if not active[i]:
                    continue

                try:
                    val_text = values[i + 1]
                    val = float(val_text)
                    channel_values[i].append(val)

                    decimals_present = self.__decimal_places(val_text)
                    if decimals_present > decimals[i]:
                        decimals[i] = decimals_present
                except (IndexError, ValueError):
                    print("WARNING: Found non numeric values for channel %s, removing channel" % \
                        name)
                    active[i] = False
                    channel_values[i] = None

        timestamps = np.asarray(timestamps, dtype=np.float64)
        for i, (name, units) in enumerate(channel_specs):
            if not active[i]:
                continue

            values = np.asarray(channel_values[i], dtype=np.float64)
            self.add_array_channel(name, units, float, decimals[i], timestamps, values)

    @staticmethod
    def __resample_array_channels(channels, start_time, end_time, frequency):
        if not channels or not channels[0].has_array_data():
            return

        timestamps = channels[0].timestamps
        if len(timestamps) == 0:
            for channel in channels:
                channel.timestamps = np.asarray([], dtype=np.float64)
                channel.values = np.asarray([], dtype=np.float32)
                channel.messages = []
                channel.frequency = frequency
            return

        # Include both endpoints when the requested cadence lands exactly on
        # the final source timestamp.  The message-backed resampler follows
        # the same contract; omitting the +1 here silently truncated replay
        # inputs loaded through the faster array-backed CSV path.
        num_msgs = math.floor(frequency * (end_time - start_time) + 1e-9) + 1
        if num_msgs <= 0:
            for channel in channels:
                data_type = np.float32 if channel.data_type is float else np.int32
                channel.timestamps = np.asarray([], dtype=np.float64)
                channel.values = np.asarray([], dtype=data_type)
                channel.messages = []
                channel.frequency = frequency
            return

        dt_step = 1.0 / frequency
        target_timestamps = start_time + np.arange(num_msgs, dtype=np.float64) * dt_step
        boundaries = target_timestamps + 0.5 * dt_step
        indexes = np.searchsorted(timestamps, boundaries, side="left") - 1
        valid = indexes >= 0

        for channel in channels:
            source_values = channel.values
            data_type = np.float32 if channel.data_type is float else np.int32
            resampled_values = np.zeros(num_msgs, dtype=data_type)
            if np.any(valid):
                resampled_values[valid] = source_values[indexes[valid]].astype(data_type,
                                                                                copy=False)

            channel.timestamps = target_timestamps
            channel.values = resampled_values
            channel.messages = []
            channel.frequency = frequency

    def __unique_channel_name(self, name):
        unique_name = name
        suffix = 2
        while unique_name in self.channels:
            unique_name = "%s %d" % (name, suffix)
            suffix += 1

        return unique_name

    def __str__(self):
        output = "Log: %s, Duration: %f s" % (self.name, (self.end() - self.start()))
        for channel_name, channel_data in self.channels.items():
            output += "\n\t%s" % channel_data
        return output

class Channel(object):
    """ Represents a singe channel of data containing a time series of values."""
    def __init__(self, name, units, data_type, decimals, messages=None,
                 timestamps=None, values=None):
        self.name = str(name)
        self.units = str(units)
        self.data_type = data_type
        self.decimals = decimals
        if messages:
            self.messages = messages
        else:
            self.messages = []
        self.timestamps = None if timestamps is None else np.asarray(timestamps, dtype=np.float64)
        self.values = None if values is None else np.asarray(values)
        self.frequency = None

    def has_array_data(self):
        return self.timestamps is not None and self.values is not None

    def sample_count(self):
        if self.has_array_data():
            return len(self.values)

        return len(self.messages)

    def sample_values(self, dtype):
        if self.has_array_data():
            values = np.asarray(self.values, dtype=dtype)
            if not values.flags.c_contiguous:
                values = np.ascontiguousarray(values)
            return values

        return np.fromiter((msg.value for msg in self.messages), dtype=dtype,
                           count=len(self.messages))

    def start(self):
        if self.has_array_data():
            return float(self.timestamps[0]) if len(self.timestamps) else 0
        elif self.messages:
            return self.messages[0].timestamp
        else:
            return 0

    def end(self):
        if self.has_array_data():
            return float(self.timestamps[-1]) if len(self.timestamps) else 0
        elif self.messages:
            return self.messages[-1].timestamp
        else:
            return 0

    def avg_frequency(self):
        """ Computes the average frequency from the samples based on the duration of the channel
        and the number of messages"""
        if self.frequency is not None:
            return self.frequency

        num_samples = self.sample_count()
        if num_samples >= 2:
            dt = self.end() - self.start()
            if dt <= 0:
                return 0
            return num_samples / dt
        else:
            return 0

    def resample(self, start_time, end_time, frequency):
        """ Resamples the data such that all messages occur at a fixed frequency.

        If multiple messages fall within the time interval between messages for the new frequency,
        the latest message will be used. When no existing messages fall within the time interval
        the most recent value will be retained. If no existing message is present within the first
        new time interval, then the first message will be initialized at 0.
        """
        if self.has_array_data():
            DataLog._DataLog__resample_array_channels([self], start_time, end_time, frequency)
            return

        if not self.messages:
            return

        # Determine how many messages this channel should have. The endpoints
        # are real samples in the CSV/CAN time base, so include both start and
        # end when the requested rate lands exactly on the final timestamp.
        duration = end_time - start_time
        if duration < 0:
            return
        num_msgs = math.floor(frequency * duration + 1e-9) + 1
        dt_step = 1.0 / frequency

        # Create a new message at each time new time point based on the frequency. As we step
        # through the new sample points we'll find the latest pre existing message to insert there,
        # and will hold that value until we find another message.
        value = 0
        t = start_time
        current_msgs_index = 0
        new_msgs = []
        for i in range(num_msgs):
            # Grab the latest message that falls in this time window, if there is one, and update
            # the current channel value
            while current_msgs_index < len(self.messages):
                msg_stamp = self.messages[current_msgs_index].timestamp

                if msg_stamp < t + 0.5 * dt_step:
                    # This message falls in the time window
                    value = self.messages[current_msgs_index].value
                    current_msgs_index += 1
                else:
                    # This messages belongs in a future window
                    break

            new_msgs.append(Message(t, value))
            t += dt_step

        self.messages = new_msgs
        self.frequency = frequency

    def __str__(self):
        return "Channel: %s, Units: %s, Decimals: %d, Messages: %d, Frequency: %.2f Hz" % \
        (self.name, self.units, self.decimals, self.sample_count(), self.avg_frequency())

class Message(object):
    """ A single message in a time series of data. """
    def __init__(self, timestamp=0, value=0):
        self.timestamp = float(timestamp)
        self.value = float(value)

    def __str__(self):
        return "t=%f, value=%f" % (self.timestamp, self.value)
