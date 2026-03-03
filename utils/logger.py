import logging

logger = logging.getLogger('shared_logger') 
# 设置日志级别
logger.setLevel(logging.WARNING)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

def get_file_handler():
    file_handler = logging.FileHandler('execute.log', mode='w') 
    file_handler.setLevel(logging.WARNING)
    file_handler.setFormatter(formatter)
    return file_handler