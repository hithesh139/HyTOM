import sys
import os
import logging
import time
from typing import Optional

class Logger:
    """
    Custom Logger class that duplicates stdout to both console and a log file.
    """
    def __init__(self, log_file: str):
        self.terminal = sys.stdout
        if os.path.dirname(log_file):
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
        self.log = open(log_file, "a")
        self.at_start_of_line = True

    def write(self, message: str):
        if not message:
            return
            
        # We want to prepend timestamp only at the beginning of a line
        processed_message = ""
        lines = message.split('\n')
        
        for i, line in enumerate(lines):
            # If we are at the start of a line and it's not an empty message
            if self.at_start_of_line and (line or i < len(lines) - 1):
                timestamp = f"[{time.strftime('%H:%M:%S')}] "
                processed_message += timestamp
                self.at_start_of_line = False
            
            processed_message += line
            
            # If this wasn't the last segment, it means there was a \n
            if i < len(lines) - 1:
                processed_message += '\n'
                self.at_start_of_line = True

        self.terminal.write(processed_message)
        self.log.write(processed_message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

def setup_logging(log_file: Optional[str] = None, level=logging.INFO):
    """
    Configure the logging module to output to both console and an optional file.
    """
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        if os.path.dirname(log_file):
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=handlers,
        force=True # Override existing config
    )
