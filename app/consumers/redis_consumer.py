import redis
import json
import threading
from app.config import config

class RedisConsumer:
    def __init__(self):
        self.client = redis.Redis(
            host=config.REDIS_HOST,
            port=config.REDIS_PORT,
            decode_responses=True
        )

    def subscribe(self, channel, handler):
        pubsub = self.client.pubsub()
        pubsub.subscribe(channel)

        for message in pubsub.listen():
            if message["type"] == "message":
                data = message["data"]
                threading.Thread(target=handler, args=(data,)).start()

    def publish(self, channel, payload):
        self.client.publish(channel, json.dumps(payload))