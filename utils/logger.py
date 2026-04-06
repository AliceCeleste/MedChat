import sys
import logging

# 创建自定义的 Logger 类
class Logger:
    def __init__(self, logger):
        self.logger = logger
        self.terminal = sys.stdout

    def write(self, message):
        # 写入终端
        self.terminal.write(message)
        # 写入日志文件（过滤空行和换行符）
        if message.strip():
            self.logger.info(message.strip())

    def flush(self):
        self.terminal.flush()


if __name__ == '__main__':
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('output.log', encoding='utf-8')
        ]
    )

    # 替换 sys.stdout
    sys.stdout = Logger(logging.getLogger())

    # 现在所有 print 都会同时输出到终端和日志文件
    print("这是一条测试信息")
    print(f"当前时间: {__import__('datetime').datetime.now()}")
    print("程序开始执行...")

    # 恢复原来的 sys.stdout（如果需要）
    # sys.stdout = sys.__stdout__