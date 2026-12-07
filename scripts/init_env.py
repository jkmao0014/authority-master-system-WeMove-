"""Create .env for Docker without shipping default credentials."""
from pathlib import Path
import secrets
p=Path(__file__).resolve().parents[1]/'.env'
if p.exists():raise SystemExit('.env already exists; move it aside before generating new credentials.')
s=lambda:secrets.token_hex(24)
p.write_text(f'WEMOVE_ADMIN_TOKEN={s()}\nSERVICE_TOKEN={s()}\nPOSTGRES_PASSWORD={s()}\nMINIO_ROOT_USER=wemove\nMINIO_ROOT_PASSWORD={s()}\n',encoding='utf-8')
p.chmod(0o600)
print('Created .env. Copy WEMOVE_ADMIN_TOKEN into the browser Settings when connecting. Do not commit .env.')
