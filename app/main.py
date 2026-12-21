from fastapi import FastAPI, HTTPException
from app.schemas import TicketRequest, RoutingResponse
from app.routing_service import RoutingService

app = FastAPI(
    title="Support Ticket Routing API",
    description="API для классификации и маршрутизации обращений пользователей",
    version="1.0.0"
)

routing_service = RoutingService()


@app.get("/health")
def health():
    """Проверка работоспособности сервиса."""
    return {
        "status": "ok",
        "service": "support-ticket-routing"
    }


@app.get("/version")
def version():
    """Информация об активной версии модели и промпта."""
    return {
        "model_version": routing_service.model_version,
        "prompt_version": routing_service.prompt_version
    }


@app.post("/predict", response_model=RoutingResponse)
def predict(request: TicketRequest):
    try:
        result = routing_service.classify(request.text)
        return result

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )

    except Exception as e:
        print(f"ОШИБКА КЛАССИФИКАЦИИ: {repr(e)}")
        raise HTTPException(
            status_code=502,
            detail=str(e)
        )
