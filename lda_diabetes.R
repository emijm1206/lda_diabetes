
# 1. paquetes
library(MASS)
library(ggplot2)
library(caret)
library(dplyr)

# 2. carga y preparación de los datos
datos <- read.csv("/Users/emiliojuarez/Desktop/diabetes.csv") %>%
  mutate(Outcome = factor(ifelse(Outcome == 1, "Diabetes", "Sano"),
                          levels = c("Sano", "Diabetes"))) %>%
  select(Glucose, BMI, Outcome)

# 3. División de conjuntos entrenamiento y prueba 70/30 
set.seed(123)
idx <- createDataPartition(datos$Outcome, p = 0.7, list = FALSE)
train <- datos[idx, ]
test <- datos[-idx, ]

# 4. Ajuste del modelo
modelo_lda <- lda(Outcome ~ Glucose + BMI, data = train)
modelo_lda

# 5. Predicción y matriz de confusión
pred_test <- predict(modelo_lda, newdata = test)
table(Real = test$Outcome, Predicho = pred_test$class)

# Precisión del modelo
accuracy <- mean(pred_test$class == test$Outcome)
paste("Precisión (test):", round(accuracy*100, 2), "%")

# 6. Gráfica: Distribución de LD1 
scores <- predict(modelo_lda)$x
viz <- data.frame(LD1 = scores[,1], Clase = train$Outcome)

ggplot(viz, aes(x = LD1, fill = Clase)) +
  geom_density(alpha = 0.5) +
  theme_minimal() +
  scale_fill_manual(values = c("darkgreen", "red")) +
  labs(title = "LDA Diabetes: Separación en LD1",
       subtitle = "Distribución de la función discriminante",
       x = "LD1", y = "Densidad")

# 7. Cálculo de frontera de decisión
beta <- modelo_lda$scaling
b1 <- beta["Glucose", 1]
b2 <- beta["BMI", 1]

mu1 <- modelo_lda$means["Sano", ]
mu2 <- modelo_lda$means["Diabetes", ]
mu_med <- (mu1 + mu2) / 2

cte <- sum(beta * mu_med)
slope <- -b1 / b2
int <- cte / b2

# 8. Gráfica: Frontera de decisión
ggplot(train, aes(x = Glucose, y = BMI, color = Outcome)) +
  geom_point(alpha = 0.6, size = 2) +
  geom_abline(slope = slope, intercept = int,
              linetype = "dashed", color = "black", linewidth = 1) +
  stat_ellipse(level = 0.95, type = "norm") +
  scale_color_manual(values = c("darkgreen", "red")) +
  theme_minimal() +
  labs(title = "LDA Diabetes: Frontera de Decisión",
       subtitle = "Glucosa vs BMI",
       x = "Glucosa", y = "BMI")

# 9. Validación cruzada leave-one-out
modelo_cv <- lda(Outcome ~ Glucose + BMI, data = datos, CV = TRUE)
cv_acc <- mean(modelo_cv$class == datos$Outcome)
paste("Precisión LOOCV:", round(cv_acc*100, 2), "%")

