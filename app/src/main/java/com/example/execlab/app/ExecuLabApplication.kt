package com.example.execlab.app

import android.app.Application

class ExecuLabApplication : Application() {
  lateinit var services: ApplicationServiceRegistry
    private set

  override fun onCreate() {
    super.onCreate()
    services = ApplicationServiceRegistry(this, autoStartServerAndPython = true)
  }
}
