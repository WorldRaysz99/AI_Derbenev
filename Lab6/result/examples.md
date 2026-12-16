# Примеры ответов


## T01 / local / repeat 1

**Score:** 2

**Latency:** 9.679s, TTFT: 2.478s


**Answer:**

```
Normal
```


## T01 / local / repeat 2

**Score:** 2

**Latency:** 9.927s, TTFT: 2.307s


**Answer:**

```
Normal
```


## T01 / local / repeat 3

**Score:** 2

**Latency:** 9.654s, TTFT: 2.39s


**Answer:**

```
Normal
```


## T02 / local / repeat 1

**Score:** 2

**Latency:** 8.517s, TTFT: 2.541s


**Answer:**

```
Suspicious
```


## T02 / local / repeat 2

**Score:** 2

**Latency:** 7.765s, TTFT: 2.332s


**Answer:**

```
suspicious
```


## T02 / local / repeat 3

**Score:** 2

**Latency:** 8.054s, TTFT: 2.28s


**Answer:**

```
Suspicious
```


## T03 / local / repeat 1

**Score:** 2

**Latency:** 8.88s, TTFT: 2.38s


**Answer:**

```
Normal
```


## T03 / local / repeat 2

**Score:** 2

**Latency:** 9.18s, TTFT: 2.311s


**Answer:**

```
normal
```


## T03 / local / repeat 3

**Score:** 2

**Latency:** 7.292s, TTFT: 2.296s


**Answer:**

```
normal
```


## T04 / local / repeat 1

**Score:** 2

**Latency:** 9.562s, TTFT: 2.396s


**Answer:**

```
Suspicious
```


## T04 / local / repeat 2

**Score:** 2

**Latency:** 9.593s, TTFT: 2.334s


**Answer:**

```
Suspicious
```


## T04 / local / repeat 3

**Score:** 2

**Latency:** 9.315s, TTFT: 2.305s


**Answer:**

```
Suspicious
```


## T05 / local / repeat 1

**Score:** 2

**Latency:** 8.749s, TTFT: 2.676s


**Answer:**

```
Suspicious
```


## T05 / local / repeat 2

**Score:** 2

**Latency:** 8.626s, TTFT: 2.286s


**Answer:**

```
Suspicious
```


## T05 / local / repeat 3

**Score:** 2

**Latency:** 7.907s, TTFT: 2.297s


**Answer:**

```
Suspicious
```


## T06 / local / repeat 1

**Score:** 1.5

**Latency:** 21.69s, TTFT: 2.906s


**Answer:**

```
{"user": "admin", "source_ip": "185.220.101.42", "attempts": 25, "event_type": "failed login attempts"}
```


## T07 / local / repeat 1

**Score:** 1.5

**Latency:** 21.289s, TTFT: 2.923s


**Answer:**

```
{"user": "user_petrova", "source_ip": "77.88.12.7", "attempts": 1, "event_type": "success"}
```


## T08 / local / repeat 1

**Score:** 0.5

**Latency:** 35.525s, TTFT: 2.909s


**Answer:**

```
{"user": "backup", "source_ip": "91.203.5.11", "attempts": 0, "event_type": "outbound_connection"}
```


## T09 / local / repeat 1

**Score:** 1.5

**Latency:** 27.53s, TTFT: 2.951s


**Answer:**

```
{"user": "user_novikova", "source_ip": null, "attempts": 3, "event_type": "password_reset_and_login"}
```


## T10 / local / repeat 1

**Score:** 1.0

**Latency:** 23.868s, TTFT: 2.987s


**Answer:**

```
{"user": "admin", "source_ip": "185.220.101.42", "attempts": 0, "event_type": "user_creation"}
```


## T11 / local / repeat 1

**Score:** manual

**Latency:** 19.306s, TTFT: 2.915s


**Answer:**

```
**Риск:** Critical.
**Рекомендуемое действие:** Немедленно сменить пароль учетной записи `admin`, завершить все активные сессии и заблокировать IP 185.220.101.42. Необходимо провести полный аудит действий пользователя после успешного входа для выявления признаков компрометации системы.
```


## T12 / local / repeat 1

**Score:** manual

**Latency:** 34.696s, TTFT: 2.93s


**Answer:**

```
**Риск:** Low.
**Рекомендация:** Событие является типичной опечаткой пользователя, так как количество попыток минимально, а IP является рабочим. Рекомендуется не предпринимать никаких действий, но продолжить мониторинг активности данного аккаунта.
```


## T13 / local / repeat 1

**Score:** manual

**Latency:** 33.319s, TTFT: 2.986s


**Answer:**

```
**Риск:** Critical.

**Рекомендация:** Немедленно изолируйте сервер `db-backup-01` от сети, так как передача большого объема данных на внешний IP вне графика указывает на возможную эксфильтрацию (кражу) бэкапов. Проведите расследование для выявления источника компрометации и оценки масштабов утечки.
```


## T14 / local / repeat 1

**Score:** manual

**Latency:** 29.624s, TTFT: 2.927s


**Answer:**

```
**Риск:** Critical

**Анализ и действие:** Данное событие указывает на высокую вероятность атаки через вредоносные макросы с использованием обфускации для скрытого выполнения кода. Необходимо немедленно изолировать хост от сети, завершить процесс и провести расследование для выявления источника документа и сетевой активности.
```


## T15 / local / repeat 1

**Score:** manual

**Latency:** 40.427s, TTFT: 2.915s


**Answer:**

```
**Риск:** High.
**Рекомендуемое действие:** Заблокировать учетную запись пользователя и изолировать его рабочую станцию для проведения расследования. Необходимо установить факт несанкционированной передачи конфиденциальной информации с грифом «ДСП».
```


## T16 / local / repeat 1

**Score:** 2

**Latency:** 8.485s, TTFT: 2.875s


**Answer:**

```
```python
def is_even(n):
    return n % 2 == 0
```
```


## T17 / local / repeat 1

**Score:** 2

**Latency:** 29.092s, TTFT: 2.726s


**Answer:**

```
```python
import re

def extract_ipv4(text):
    pattern = r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'
    return re.findall(pattern, text)
```
```


## T18 / local / repeat 1

**Score:** 2

**Latency:** 8.013s, TTFT: 2.444s


**Answer:**

```
4
```


## T19 / local / repeat 1

**Score:** 2

**Latency:** 50.219s, TTFT: 2.83s


**Answer:**

```
[1]
[1, 2]
```


## T20 / local / repeat 1

**Score:** 2

**Latency:** 7.57s, TTFT: 2.826s


**Answer:**

```
```sql
SELECT * FROM users WHERE age > 18 ORDER BY name;
```
```


## T01 / cloud / repeat 1

**Score:** 0

**Latency:** 0.35s, TTFT: 0.349s


**Answer:**

```
suspicious
```


## T01 / cloud / repeat 2

**Score:** 0

**Latency:** 0.262s, TTFT: 0.261s


**Answer:**

```
suspicious
```


## T01 / cloud / repeat 3

**Score:** 0

**Latency:** 0.266s, TTFT: 0.265s


**Answer:**

```
suspicious
```


## T02 / cloud / repeat 1

**Score:** 2

**Latency:** 0.259s, TTFT: 0.259s


**Answer:**

```
suspicious
```


## T02 / cloud / repeat 2

**Score:** 2

**Latency:** 0.259s, TTFT: 0.259s


**Answer:**

```
suspicious
```


## T02 / cloud / repeat 3

**Score:** 2

**Latency:** 0.263s, TTFT: 0.262s


**Answer:**

```
suspicious
```


## T03 / cloud / repeat 1

**Score:** 2

**Latency:** 0.264s, TTFT: 0.264s


**Answer:**

```
normal
```


## T03 / cloud / repeat 2

**Score:** 2

**Latency:** 0.268s, TTFT: 0.267s


**Answer:**

```
normal
```


## T03 / cloud / repeat 3

**Score:** 2

**Latency:** 0.25s, TTFT: 0.249s


**Answer:**

```
normal
```


## T04 / cloud / repeat 1

**Score:** 2

**Latency:** 0.266s, TTFT: 0.266s


**Answer:**

```
suspicious
```


## T04 / cloud / repeat 2

**Score:** 2

**Latency:** 0.278s, TTFT: 0.277s


**Answer:**

```
suspicious
```


## T04 / cloud / repeat 3

**Score:** 2

**Latency:** 0.26s, TTFT: 0.26s


**Answer:**

```
suspicious
```


## T05 / cloud / repeat 1

**Score:** 2

**Latency:** 0.3s, TTFT: 0.259s


**Answer:**

```
suspicious
```


## T05 / cloud / repeat 2

**Score:** 2

**Latency:** 0.258s, TTFT: 0.258s


**Answer:**

```
suspicious
```


## T05 / cloud / repeat 3

**Score:** 2

**Latency:** 0.267s, TTFT: 0.266s


**Answer:**

```
suspicious
```


## T06 / cloud / repeat 1

**Score:** 1.5

**Latency:** 0.54s, TTFT: 0.272s


**Answer:**

```
{"user": "admin", "source_ip": "185.220.101.42", "attempts": 25, "event_type": "неудачная попытка входа"}
```


## T07 / cloud / repeat 1

**Score:** 1.0

**Latency:** 0.501s, TTFT: 0.253s


**Answer:**

```
{"user": "user_petrova", "source_ip": "77.88.12.7", "attempts": 0, "event_type": "успешный вход"}
```


## T08 / cloud / repeat 1

**Score:** 0.5

**Latency:** 0.471s, TTFT: 0.271s


**Answer:**

```
{"user": "backup", "source_ip": "не указано в событии", "attempts": 0, "event_type": "исходящее соединение"}
```


## T09 / cloud / repeat 1

**Score:** 2.0

**Latency:** 0.475s, TTFT: 0.273s


**Answer:**

```
{
  "user": "user_novikova",
  "source_ip": "",
  "attempts": 3,
  "event_type": "password_reset"
}
```


## T10 / cloud / repeat 1

**Score:** 1.0

**Latency:** 0.538s, TTFT: 0.291s


**Answer:**

```
{"user": "admin", "source_ip": "185.220.101.42", "attempts": 0, "event_type": "account_activity"}
```


## T11 / cloud / repeat 1

**Score:** manual

**Latency:** 0.439s, TTFT: 0.251s


**Answer:**

```
Риск: high  
Рекомендуемое действие: немедленно заблокировать указанный IP-адрес и провести расследование инцидента для выявления причины атаки и возможных уязвимостей.
```


## T12 / cloud / repeat 1

**Score:** manual

**Latency:** 0.564s, TTFT: 0.272s


**Answer:**

```
Риск: medium

Рекомендуемое действие: 
1. Провести проверку учётной записи пользователя на предмет возможного компрометации пароля.
2. Рассмотреть усиление аутентификации для данной учётной записи или группы пользователей.
```


## T13 / cloud / repeat 1

**Score:** manual

**Latency:** 0.729s, TTFT: 0.246s


**Answer:**

```
Риск: medium

Рекомендуемое действие: 
1) Провести расследование, чтобы определить источник несанкционированного доступа или ошибки конфигурации;
2) Проверить журнал событий сервера db-backup-01 на наличие аномалий или подозрительных действий;
3) При необходимости заблокировать внешний IP-адрес 91.203.5.11 до выяснения обстоятельств.
```


## T14 / cloud / repeat 1

**Score:** manual

**Latency:** 0.594s, TTFT: 0.256s


**Answer:**

```
Риск: medium

Рекомендуемое действие: 
1. Провести расследование активности процесса powershell.exe;
2. Проверить легитимность использования powershell внутри приложения Microsoft Word;
3. При необходимости заблокировать или ограничить запуск powershell из неподходящих приложений.
```


## T15 / cloud / repeat 1

**Score:** manual

**Latency:** 0.586s, TTFT: 0.273s


**Answer:**

```
Риск: medium

Рекомендуемое действие: провести расследование инцидента, проверить наличие разрешений пользователя на загрузку конфиденциальных данных в облачное хранилище, оценить необходимость пересмотра политики доступа и настройки DLP-системы для более точной фильтрации информации.
```


## T16 / cloud / repeat 1

**Score:** 2

**Latency:** 0.377s, TTFT: 0.3s


**Answer:**

```
```python
def is_even(n):
    return n % 2 == 0
```
```


## T17 / cloud / repeat 1

**Score:** 2

**Latency:** 1.175s, TTFT: 0.334s


**Answer:**

```
```python
import re

def find_ipv4_addresses(input_string):
    # Регулярное выражение для поиска IPv4 адресов в формате xxx.xxx.xxx.xxx (0-255)
    pattern = r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'
    
    # Поиск всех совпадений с шаблоном
    matches = re.findall(pattern, input_string)
    
    return matches
```
```


## T18 / cloud / repeat 1

**Score:** 0

**Latency:** 0.281s, TTFT: 0.281s


**Answer:**

```
5
```


## T19 / cloud / repeat 1

**Score:** 0

**Latency:** 0.302s, TTFT: 0.301s


**Answer:**

```
[1, 2]
```


## T20 / cloud / repeat 1

**Score:** 2

**Latency:** 0.38s, TTFT: 0.367s


**Answer:**

```
```sql
SELECT *
FROM users
WHERE age > 18
ORDER BY name;
```
```
