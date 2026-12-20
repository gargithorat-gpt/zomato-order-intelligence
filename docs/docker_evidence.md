*To be filled in after running these on your machine (paste the real output under each command):*

```
$ docker build -t order-intel .

$ docker run --rm -d -p 8000:8000 --name order-intel order-intel

$ curl localhost:8000/health

```

If Docker cannot be installed on your machine, replace this file with one sentence saying so: the Dockerfile is
committed and graded by reading, and the same API runs locally with
`PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000`.
