/* guia.js — navegación del recorrido de la guía (solo UI; sin reglas de negocio). */
(function () {
  var pasos = Array.prototype.slice.call(document.querySelectorAll("[data-paso]"));
  var tarjetas = Array.prototype.slice.call(document.querySelectorAll("[data-tarjeta]"));
  var cuadricula = document.getElementById("guia-cuadricula");
  var estado = document.getElementById("guia-estado");
  var anterior = document.getElementById("btn-anterior");
  var siguiente = document.getElementById("btn-siguiente");
  var pausa = document.getElementById("btn-pausa");
  var actual = 0;

  function marcarTarjeta() {
    tarjetas.forEach(function (tarjeta, i) {
      if (i === actual) { tarjeta.setAttribute("aria-current", "step"); }
      else { tarjeta.removeAttribute("aria-current"); }
    });
  }

  function mostrar(indice, conDesplazamiento) {
    actual = Math.min(Math.max(indice, 0), pasos.length - 1);
    pasos.forEach(function (paso, i) { paso.hidden = i !== actual; });
    anterior.disabled = actual === 0;
    siguiente.disabled = actual === pasos.length - 1;
    marcarTarjeta();
    var titulo = pasos[actual].querySelector("h3").textContent;
    estado.textContent = "Paso " + (actual + 1) + " de " + pasos.length + ": " + titulo;
    if (conDesplazamiento && pasos[actual].scrollIntoView) {
      try { pasos[actual].scrollIntoView({ block: "nearest" }); } catch (e) { pasos[actual].scrollIntoView(); }
    }
  }

  anterior.addEventListener("click", function () { mostrar(actual - 1, true); });
  siguiente.addEventListener("click", function () { mostrar(actual + 1, true); });
  pausa.addEventListener("click", function () {
    var detenido = cuadricula.classList.toggle("guia-pausa");
    pausa.textContent = detenido ? "Reanudar" : "Pausar";
  });
  document.addEventListener("keydown", function (evento) {
    if (evento.ctrlKey || evento.altKey || evento.metaKey) { return; }
    if (evento.key === "ArrowRight") { mostrar(actual + 1, true); }
    if (evento.key === "ArrowLeft") { mostrar(actual - 1, true); }
  });

  mostrar(0, false);
})();
