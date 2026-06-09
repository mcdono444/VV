FROM python:3.10-slim

WORKDIR /app

# Instala dependências
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia credenciais Firebase (service account JSON)
COPY firebase.json .

# Copia o código da aplicação
COPY . .

# Expose porta (Render usa a env PORT)
EXPOSE 8000

# Roda FastAPI na porta definida pelo Render
CMD uvicorn main:app --host 0.0.0.0 --port $PORT

