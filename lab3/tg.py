from telethon import TelegramClient, events
from telethon.tl.functions.channels import JoinChannelRequest
from kafka import KafkaProducer
import json
import asyncio

api_id = "<API id here>"
api_hash = "API hash here"
client = TelegramClient('session', api_id, api_hash)

producer = KafkaProducer(
    bootstrap_servers='localhost:9092',
    value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode('utf-8')
)

channels = ['qwerty858543', ]

@client.on(events.NewMessage(chats=channels))
async def handler(event):
    sender = await event.get_sender()
    username = sender.username or str(sender.id)
    msg_data = {"username": username,"timestamp": event.message.date.isoformat()}
    print(f"Новое сообщение в канале: {username}: {msg_data['timestamp']}")
    producer.send('telegram_messages', msg_data)
    producer.flush()

async def main():
    await client.start()
    for ch_id in channels:
        try:
            entity = await client.get_entity(ch_id)
            await client(JoinChannelRequest(entity))
        except Exception as e:
            print(f"Не удалось присоединиться к каналу {ch_id}: {e}")

    await client.run_until_disconnected()

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
